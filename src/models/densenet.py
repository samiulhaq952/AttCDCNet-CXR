#!/usr/bin/env python
# coding: utf-8

# In[49]:


import torch
import torchvision.models as models
import torchvision.transforms as transforms
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10, ImageFolder
import torch.nn.functional as F

import ssl

from enhancement import TransitionBlock, AttentionBlock
from sklearn.metrics import precision_score, recall_score
import json


# In[50]:


# Define transformations
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# In[52]:


# Define paths to train, test, and validation data
train_dir = './data/train'
test_dir = './data/test'
val_dir = './data/val'

# Create datasets
train_dataset = ImageFolder(root=train_dir, transform=transform)
test_dataset = ImageFolder(root=test_dir, transform=transform)
val_dataset = ImageFolder(root=val_dir, transform=transform)

# Optionally, you can create data loaders for each dataset
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=64, shuffle=False)


# In[53]:


# # Define the DenseNet model
model = models.densenet121(pretrained=True)


# In[55]:


# Freeze the pre-trained weights
for param in model.parameters():
    param.requires_grad = False


# In[56]:


# Modify the last layer to fit your task
num_ftrs = model.classifier.in_features
num_classes = 4
model.classifier = nn.Linear(num_ftrs, num_classes)


# In[57]:


# Define loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
# scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)


# In[58]:


# Move model to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)


# In[59]:


torch.cuda.is_available()


# In[62]:


num_epochs = 20
save_interval = 2

# Training loop
metrics = []
for epoch in range(num_epochs):
    # Training phase
    model.train()
    running_loss = 0.0
    correct_train = 0
    total_train = 0
    all_preds_train = []
    all_labels_train = []
    
    for i, data in enumerate(train_loader, 0):
        inputs, labels = data[0].to(device), data[1].to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        _, predicted = torch.max(outputs, 1)
        total_train += labels.size(0)
        correct_train += (predicted == labels).sum().item()
        all_preds_train.extend(predicted.cpu().numpy())
        all_labels_train.extend(labels.cpu().numpy())
    
    train_accuracy = 100 * correct_train / total_train
    train_loss = running_loss / len(train_loader)
    train_precision = precision_score(all_labels_train, all_preds_train, average='weighted')
    train_recall = recall_score(all_labels_train, all_preds_train, average='weighted')

    # Validation phase
    model.eval()
    val_loss = 0.0
    correct_val = 0
    total_val = 0
    all_preds_val = []
    all_labels_val = []

    with torch.no_grad():
        for data in val_loader:
            inputs, labels = data[0].to(device), data[1].to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            
            _, predicted = torch.max(outputs, 1)
            total_val += labels.size(0)
            correct_val += (predicted == labels).sum().item()
            all_preds_val.extend(predicted.cpu().numpy())
            all_labels_val.extend(labels.cpu().numpy())

    val_accuracy = 100 * correct_val / total_val
    val_loss = val_loss / len(val_loader)
    val_precision = precision_score(all_labels_val, all_preds_val, average='weighted')
    val_recall = recall_score(all_labels_val, all_preds_val, average='weighted')

    print(f"Epoch {epoch+1}, Training Loss: {train_loss}, Training Accuracy: {train_accuracy}%, Training Precision: {train_precision}, Training Recall: {train_recall}")
    print(f"Epoch {epoch+1}, Validation Loss: {val_loss}, Validation Accuracy: {val_accuracy}%, Validation Precision: {val_precision}, Validation Recall: {val_recall}")

    # Save metrics
    epoch_metrics = {
        'epoch': epoch + 1,
        'train_loss': train_loss,
        'train_accuracy': train_accuracy,
        'train_precision': train_precision,
        'train_recall': train_recall,
        'val_loss': val_loss,
        'val_accuracy': val_accuracy,
        'val_precision': val_precision,
        'val_recall': val_recall
    }

    metrics.append(epoch_metrics)
    a = open('working', 'a')
    a.write(f'{str(epoch_metrics)}\n')
    a.close()

    # Save model weights every save_interval epochs
    if (epoch + 1) % save_interval == 0:
        torch.save(model.state_dict(), f'./checkpoints/densenet_epoch_{epoch+1}.pth')

# Save metrics to JSON file
with open('metrics.json', 'w') as f:
    json.dump(metrics, f, indent=4)

print('Finished Training')

