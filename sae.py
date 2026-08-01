# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 14:39:36 2026

@author: dbf98
"""
# Imports 

## Data Manipulation
import pandas as pd
import numpy as np
import gc
from sklearn.preprocessing import LabelEncoder as le

## Modelling imports
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.optim as optim
import torch.utils.data


if torch.cuda.is_available():
    device = torch.device("cuda")
    print("Device is cuda")
else:
    device = torch.device("cpu")
    print("Device is cpu")

# Importing Datasets
test_set = pd.read_parquet(r'C:\Users\dbf98\Desktop\Python_Projects\Song_Recommendation\data\processed\splits\test_set.pkl')
validation_set = pd.read_parquet(r'C:\Users\dbf98\Desktop\Python_Projects\Song_Recommendation\data\processed\splits\validation_set.pkl')
training_set = pd.read_parquet(r'C:\Users\dbf98\Desktop\Python_Projects\Song_Recommendation\data\processed\splits\cv_training_set.pkl')

# Label encoding user_id and track_id
track_encoder = le()
all_track_ids = pd.concat([test_set['track_id'], validation_set['track_id'], training_set['track_id']]).unique()
track_encoder.fit(all_track_ids)

for set in [test_set, validation_set, training_set]:
    user_encoder = le()
    set['user_id'] = user_encoder.fit_transform(set['user_id'])    
    set['track_id'] = track_encoder.transform(set['track_id'])    

max_test_track = test_set['track_id'].max()
max_validation_track = validation_set['track_id'].max()
max_train_track = training_set['track_id'].max()
num_tracks = max(max_test_track, max_validation_track, max_train_track) + 1
print(num_tracks)

num_test = test_set['user_id'].nunique()
num_validation = validation_set['user_id'].nunique()
num_train = training_set['user_id'].nunique()
num_users = num_test + num_validation + num_train
print(num_users)

test_set.head()

# Properly converting data into sparse matrix format, ready for SAE input. This is important to optimize memory that all those 0s would usually take up if I use a dictionary/array format
def convert(data, total_tracks, total_users):
    
    # First step is getting the indices that represents all the users and all of the tracks + the log playcount values
    user_indices = data['user_id'].values
    track_indices = data['track_id'].values
    log_playcount_values = data['log_playcount'].values
    
    indices = torch.tensor(np.vstack([user_indices, track_indices]), dtype = torch.long) # Indices has user_indices on top of the stacked torch array representing the user listening to a track, and below it is the track that the user listen to
    values = torch.tensor(log_playcount_values, dtype = torch.float32) # Separate 1D torch array that represents the log playcounts
    
    sparse_matrix = torch.sparse_coo_tensor(indices, values, size = (total_users, total_tracks)) # Combining it all here to make a sparse matrix, should have O(1)
    
    return sparse_matrix.coalesce()
    

test_set_converted = convert(test_set, num_tracks, num_users)
del test_set
gc.collect()
validation_set_converted = convert(validation_set, num_tracks, num_users)
del validation_set
gc.collect()
training_set_converted = convert(training_set, num_tracks, num_users)  
del training_set
gc.collect()

# Creating architecture for SAE
class SAE(nn.Module):
    def __init__(self, tracks):
        super(SAE, self).__init__()
        # Encoder Layer
        self.fc1 = nn.Linear(tracks, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        
        # Decoder Layer
        self.fc4 = nn.Linear(64, 128)
        self.fc5 = nn.Linear(128, 256)
        self.fc6 = nn.Linear(256, tracks)
        
        # Dropout for overfitting
        self.dropout1 = nn.Dropout(0.15)
        self.dropout2 = nn.Dropout(0.15)
        self.dropout3 = nn.Dropout(0.15)
        self.dropout4 = nn.Dropout(0.15)
        self.dropout5 = nn.Dropout(0.15)
        
        # Activation function 
        self.activation = nn.ReLU()
        
    def encoder(self, x):
        x = self.activation(self.fc1(x))
        x = self.dropout1(x)
        x = self.activation(self.fc2(x))
        x = self.dropout2(x)
        x = self.activation(self.fc3(x))
        x = self.dropout3(x)
        return x
    
    def decoder(self, x):
        x = self.activation(self.fc4(x))
        x = self.dropout4(x)
        x = self.activation(self.fc5(x))
        x = self.dropout5(x)
        x = self.fc6(x)
        return x
        
    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x
        
sae = SAE(num_tracks).to(device)

criterion = nn.L1Loss()
optimizer = optim.Adam(
    sae.parameters(), 
    lr=0.001, 
    weight_decay=1e-5
)


def get_batch(sparse_tensor, start_user, end_user): # Helper function to slice the data by batch
    indices = torch.arange(start_user, end_user, dtype = torch.long)
    sub_sparse = torch.index_select(sparse_tensor, 0, indices)
    return sub_sparse.to_dense().to(device) # moves batch of data from cpu to gpu for model training
    
def validation(model, criterion, val_sparse, batch_size, num_users): # Helper function to run validations during training

    model.eval() # Temporary switch to model evaluation
    val_loss = 0.0
    s = 0.
    
    with torch.no_grad():
        
        for user in range(0, num_users, batch_size):    
            
            end_user = min(user + batch_size, num_users)
            
            inputs = get_batch(val_sparse, user, end_user)
            
            if torch.sum(inputs) == 0: # If the specific split does not has any listening history for the user then it is passed
                continue
            
            non_zero_mask = inputs > 0 # Actual songs that user has playcounts for
            
            if non_zero_mask.any():
                
                output = model(inputs)
                loss = criterion(output[non_zero_mask], inputs[non_zero_mask])
                val_loss += loss.item()
                s += 1.0
                
    model.train() # Revert back to training
    return val_loss/max(s, 1.0)
            
            

nb_epoch = 50
batch_size = 1024

# Training SAE
for epoch in range(0, nb_epoch):
    train_loss = 0
    s = 0.
        
    for user in range(0, num_train, batch_size):
        
        end_user = min(user + batch_size, num_train) # gets the indice of the last user within the batch
        
        inputs = get_batch(training_set_converted, user, end_user) # Gets the vectorized listening history of the user and formats data to [1, num_tracks]
        
        if torch.sum(inputs) == 0: # If the specific split does not has any listening history for the user then it is passed
            continue
        
        non_zero_mask = inputs > 0 # Actual songs that user has playcounts for
        
        if non_zero_mask.any():
            
            optimizer.zero_grad()
            output = sae(inputs)
            loss = criterion(output[non_zero_mask], inputs[non_zero_mask])
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            s += 1.0
            
    val_loss = validation(sae, criterion, validation_set_converted, batch_size, num_validation)
    
    print(f"Epoch {epoch + 1}/{nb_epoch} | Train Loss: {train_loss / max(s, 1.0):.6f} | Val Loss: {val_loss:.6f}")
            
        
        
    
        
        
        
        