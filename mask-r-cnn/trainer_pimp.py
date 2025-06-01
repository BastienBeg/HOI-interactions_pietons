import torch
import ignite.metrics.confusion_matrix
import torch.nn as nn
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader, random_split
import mask_rcnn as mk
from torchvision.ops import box_iou
import custom_dl as dl
import matplotlib.pyplot as plt
import pandas as pd
import os
import json
from datetime import datetime
from tqdm import tqdm
import numpy as np
from pathlib import Path

class HOITrainer:
    def __init__(self, config_path=None):
        # Configuration par défaut
        self.config = {
            'json_file': "data/dataset.json",
            'root_dir': "data",
            'batch_size': 1,
            'learning_rate': 1e-4,
            'num_epochs': 100,
            'train_split': 0.8,
            'save_interval': 10,  # Sauvegarder tous les 10 epochs
            'device': 'cpu',
            'checkpoint_dir': 'checkpoints',
            'results_dir': 'results',
            'resume_from': None,  # Chemin vers un checkpoint pour reprendre l'entraînement
        }
        
        # Charger la config depuis un fichier si fourni
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                user_config = json.load(f)
                self.config.update(user_config)
        
        # Créer les dossiers nécessaires
        os.makedirs(self.config['checkpoint_dir'], exist_ok=True)
        os.makedirs(self.config['results_dir'], exist_ok=True)
        
        # Initialiser les listes pour les métriques
        self.train_losses = []
        self.val_losses = []
        self.accuracies = []
        self.epoch_times = []
        
        # Fichier CSV pour sauvegarder les performances
        self.csv_file = os.path.join(self.config['results_dir'], 'training_metrics.csv')
        self.init_csv()
        
        # Modèle et optimiseur
        self.model = None
        self.optimizer = None
        # On pondère la loss pour les classes déséquilibrées (not_concerned est bcp plus fréquente et using est envion 4* plus que passif)
        weights = torch.tensor([0.1, 0.5, 2.0], dtype=torch.float32).to(self.config['device'])
        self.criterion = CrossEntropyLoss(weight=weights)
        self.start_epoch = 0
        
    def init_csv(self):
        """Initialise le fichier CSV pour les métriques"""
        if not os.path.exists(self.csv_file):
            df = pd.DataFrame(columns=[
                'epoch', 'accuracy', 'train_loss', 'val_loss', 'epoch_time', 
                'checkpoint_path', 'timestamp'
            ])
            df.to_csv(self.csv_file, index=False)
    
    def setup_data(self):
        """Configure les dataloaders train/validation"""
        print("📊 Configuration des données...")
        
        # Charger le dataset complet
        full_dataloader, full_dataset = dl.create_hoi_dataloader(
            json_file=self.config['json_file'],
            root_dir=self.config['root_dir'],
            batch_size=self.config['batch_size'],
            shuffle=False  # On fait le shuffle dans le split
        )
        
        # Division train/validation
        dataset_size = len(full_dataset)
        train_size = int(self.config['train_split'] * dataset_size)
        val_size = dataset_size - train_size
        
        train_dataset, val_dataset = random_split(
            full_dataset, 
            [train_size, val_size],
            generator=torch.Generator().manual_seed(42)  # Pour la reproductibilité
        )
        
        # Créer les dataloaders
        self.train_loader = DataLoader(
            train_dataset, 
            batch_size=self.config['batch_size'], 
            shuffle=True,
            collate_fn=full_dataloader.collate_fn if hasattr(full_dataloader, 'collate_fn') else None
        )
        
        self.val_loader = DataLoader(
            val_dataset, 
            batch_size=self.config['batch_size'], 
            shuffle=False,
            collate_fn=full_dataloader.collate_fn if hasattr(full_dataloader, 'collate_fn') else None
        )
        
        print(f"📈 Dataset divisé: {train_size} échantillons d'entraînement, {val_size} de validation")
        
    def setup_model(self):
        """Configure le modèle et l'optimiseur"""
        print("🤖 Configuration du modèle...")
        
        self.model = mk.MaskRCNNWithHOI()
        self.model.to(self.config['device'])
        
        # Geler Mask R-CNN, entraîner seulement la tête HOI
        self.model.maskrcnn.eval()
        self.model.hoi_head.train()
        
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), 
            lr=self.config['learning_rate']
        )
        
        # Reprendre l'entraînement si spécifié
        if self.config['resume_from']:
            self.load_checkpoint(self.config['resume_from'])

    def save_checkpoint(self, epoch, accuracy, train_loss, val_loss):
        """Sauvegarde un checkpoint"""
        checkpoint_name = f"checkpoint_epoch_{epoch:03d}.pth"
        checkpoint_path = os.path.join(self.config['checkpoint_dir'], checkpoint_name)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'accuracy': accuracy,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'config': self.config,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
        }
        
        torch.save(checkpoint, checkpoint_path)
        print(f"💾 Checkpoint sauvegardé: {checkpoint_path}")
        return checkpoint_path
    
    def load_checkpoint(self, checkpoint_path):
        """Charge un checkpoint"""
        print(f"📂 Chargement du checkpoint: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.config['device'])
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.start_epoch = checkpoint['epoch'] + 1
        
        if 'train_losses' in checkpoint:
            self.train_losses = checkpoint['train_losses']
        if 'val_losses' in checkpoint:
            self.val_losses = checkpoint['val_losses']
        if 'accuracies' in checkpoint:
            self.accuracies = checkpoint['accuracies']
        
        print(f"✅ Checkpoint chargé. Reprise à l'epoch {self.start_epoch}")
    
    def train_epoch(self):
        """Entraîne le modèle pour une époque"""
        self.model.hoi_head.train()
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc="🏃 Entraînement", leave=False)
        
        for images, targets in pbar:
            # Déplacer vers le device
            images = [img.to(self.config['device']) for img in images]
            targets = [{k: v.to(self.config['device']) for k, v in t.items()} for t in targets]
            
            # Forward pass
            outputs = self.model(images)
            # Collecter les logits et labels HOI
            hoi_logits_all = []
            hoi_labels_all = []
            
            for i in range(len(images)):
                if outputs[i]["hoi_logits"] is not None:
                    hoi_logit = outputs[i]["hoi_logits"]
                    hoi_labels = dl.create_target(outputs[i], targets[i])
                    
                    if hoi_logit.numel() > 0:
                        hoi_logits_all.append(hoi_logit)
                        hoi_labels_all.append(hoi_labels)
            
            if len(hoi_logits_all) == 0:
                continue  # Pas de paires détectées
            
            

            # Calcul de la loss
            logits = torch.cat(hoi_logits_all, dim=0)
            labels = torch.cat(hoi_labels_all, dim=0)
            loss = self.criterion(logits, labels)
            
            # Backpropagation
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Mise à jour de la barre de progression
            pbar.set_postfix({'Loss': f'{loss.item():.4f}'})
        
        return total_loss / max(num_batches, 1)
    
    def validate_epoch(self):
        """Évalue le modèle sur le set de validation"""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        accuracy = []
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="🔍 Validation", leave=False)
            
            for images, targets in pbar:
                images = [img.to(self.config['device']) for img in images]
                targets = [{k: v.to(self.config['device']) for k, v in t.items()} for t in targets]
                
                outputs = self.model(images)
                
                hoi_logits_all = []
                hoi_labels_all = []
                
                for i in range(len(images)):
                    if outputs[i]["hoi_logits"] is not None:
                        hoi_logit = outputs[i]["hoi_logits"]
                        hoi_labels = dl.create_target(outputs[i], targets[i])
                        
                        if hoi_logit.numel() > 0:
                            hoi_logits_all.append(hoi_logit)
                            hoi_labels_all.append(hoi_labels)
                
                if len(hoi_logits_all) == 0:
                    continue
                
                logits = torch.cat(hoi_logits_all, dim=0)
                labels = torch.cat(hoi_labels_all, dim=0)
                loss = self.criterion(logits, labels)

                main_pair_index = labels != 0
                hoi_labels = labels[main_pair_index]
                hoi_logits = logits[main_pair_index]
                accuracy.append((hoi_logits.argmax(dim=1) == hoi_labels).float().mean().item())
                
                total_loss += loss.item()
                num_batches += 1
                
                pbar.set_postfix({'Val Loss': f'{loss.item():.4f}'})
        
        return total_loss / max(num_batches, 1), sum(accuracy) / num_batches
    
    def get_current_accuracy(self):
        return self.validate_epoch()[1]

    def update_csv(self, epoch, accuracy, train_loss, val_loss, epoch_time, checkpoint_path):
        """Met à jour le fichier CSV avec les métriques"""
        new_row = {
            'epoch': epoch,
            'accuracy': accuracy,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'epoch_time': epoch_time,
            'checkpoint_path': checkpoint_path,
            'timestamp': datetime.now().isoformat()
        }
        
        df = pd.read_csv(self.csv_file)
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(self.csv_file, index=False)
    
    def plot_accuracy(self, save_path=None):
        """Trace et sauvegarde la courbe de la précision"""


    def plot_losses(self, save_path=None):
        """Trace et sauvegarde les courbes de loss"""
        if not self.train_losses or not self.val_losses:
            return
        
        plt.figure(figsize=(12, 5))
        
        # Loss curves
        plt.subplot(1, 2, 1)
        epochs = range(1, len(self.train_losses) + 1)
        plt.plot(epochs, self.train_losses, 'b-', label='Train Loss', linewidth=2)
        plt.plot(epochs, self.val_losses, 'r-', label='Validation Loss', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Learning rate (si disponible)
        plt.subplot(1, 2, 2)
        if hasattr(self.optimizer, 'param_groups'):
            current_lr = self.optimizer.param_groups[0]['lr']
            plt.axhline(y=current_lr, color='g', linestyle='--', label=f'LR: {current_lr:.2e}')
            plt.xlabel('Epoch')
            plt.ylabel('Learning Rate')
            plt.title('Learning Rate')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.config['results_dir'], 'training_curves.png')
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"📊 Graphiques sauvegardés: {save_path}")
    
    def train(self):
        """Boucle d'entraînement principale"""
        print("🚀 Début de l'entraînement HOI")
        print(f"Configuration: {self.config}")
        
        # Configuration
        self.setup_data()
        self.setup_model()
        
        # Boucle d'entraînement
        pbar_epochs = tqdm(
            range(self.start_epoch, self.config['num_epochs']), 
            desc="🏋️ Epochs",
            initial=self.start_epoch,
            total=self.config['num_epochs']
        )
        
        for epoch in pbar_epochs:
            epoch_start_time = datetime.now()
            
            # Entraînement
            train_loss = self.train_epoch()
            
            # Validation
            val_loss, accuracy = self.validate_epoch()
            
            # Calcul du temps
            epoch_time = (datetime.now() - epoch_start_time).total_seconds()
            
            # Mise à jour des listes
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.accuracies.append(accuracy)
            self.epoch_times.append(epoch_time)
            
            # Mise à jour de la barre de progression
            pbar_epochs.set_postfix({
                'Train Loss': f'{train_loss:.4f}',
                'Val Loss': f'{val_loss:.4f}',
                'Time': f'{epoch_time:.1f}s'
            })
            
            # Sauvegarde périodique
            checkpoint_path = ""
            if (epoch + 1) % self.config['save_interval'] == 0:
                checkpoint_path = self.save_checkpoint(epoch, accuracy, train_loss, val_loss)
            
            # Mise à jour du CSV
            self.update_csv(epoch, accuracy, train_loss, val_loss, epoch_time, checkpoint_path)
            
            # Tracer les courbes tous les 3 epochs
            if (epoch + 1) % 100 == 0:
                self.plot_losses()
        
        # Sauvegarde finale
        final_checkpoint = self.save_checkpoint(
            self.config['num_epochs'] - 1,
            self.accuracies[-1], 
            self.train_losses[-1], 
            self.val_losses[-1]
        )
        
        # Graphiques finaux
        self.plot_losses()
        
        print("🎉 Entraînement terminé!")
        print(f"📁 Résultats sauvegardés dans: {self.config['results_dir']}")
        print(f"💾 Checkpoints dans: {self.config['checkpoint_dir']}")
        print(f"📊 Métriques dans: {self.csv_file}")


def main():
    """Fonction principale avec exemple d'utilisation"""
    
    # Configuration personnalisée (optionnel)
    config = {
        'json_file': "data/dataset.json",
        'root_dir': "data",
        'batch_size': 4,
        'learning_rate': 5e-4,
        'num_epochs': 400,
        'train_split': 0.7,
        'save_interval': 5,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'checkpoint_dir': 'checkpoints',
        'results_dir': 'results',
        'resume_from': 'checkpoints/checkpoint_epoch_078.pth',  # Pour reprendre l'entraînement
    }
    
    # Sauvegarder la config
    with open('training_config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    # Créer et lancer l'entraîneur
    trainer = HOITrainer('training_config.json')
    trainer.train()


if __name__ == "__main__":
    main()