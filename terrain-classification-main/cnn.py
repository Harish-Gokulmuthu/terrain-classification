import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import numpy as np
import math
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# ---------------------------
# Dataset Class
# ---------------------------
class TactileVariableDataset(Dataset):
    def __init__(self, lines, sensor_scaler=None, hand_scaler=None, fit_scalers=False):
        self.samples = lines
        self.labels_map = {
            'asphalt': 0,
            'cork': 1,
            'grass': 2,
            'gravel': 3,
            'lab': 4,
            'laminate_wood': 5,
            'pebble': 6,
            'sand': 7
        }

        self.sensor_scaler = sensor_scaler
        self.hand_scaler = hand_scaler

        all_sensor, all_hand = [], []
        for line in lines:
            line = line.strip()
            features_str, label_str = line.rsplit(',', 1)
            features = list(map(float, features_str.split(',')))  # 414 tactile sensor features and 33 hand designed features
            sensor = features[:414]
            hand = features[414:414 + 33]
            all_sensor.append(sensor)
            all_hand.append(hand)

        all_sensor = np.array(all_sensor)
        all_hand = np.array(all_hand)

        if fit_scalers:
            self.sensor_scaler.fit(all_sensor)
            self.hand_scaler.fit(all_hand)

        self.all_sensor_scaled = self.sensor_scaler.transform(all_sensor)
        self.all_hand_scaled = self.hand_scaler.transform(all_hand)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sensor = self.all_sensor_scaled[idx].reshape(6, 69)
        hand = self.all_hand_scaled[idx]
        label_str = self.samples[idx].rsplit(',', 1)[1].strip()
        label = self.labels_map[label_str]                          # map label to int
        return torch.tensor(sensor, dtype=torch.float32), torch.tensor(hand, dtype=torch.float32), label

# ---------------------------
# CNN Model (LayerNorm fix)
# ---------------------------
class CNN1DTactileNet(nn.Module):
    def __init__(self):
        super(CNN1DTactileNet, self).__init__()
        self.conv1 = nn.Conv1d(6, 64, kernel_size=5)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=5)
        self.bn2 = nn.BatchNorm1d(64)
        self.conv3 = nn.Conv1d(64, 128, kernel_size=5)
        self.bn3 = nn.BatchNorm1d(128)
        self.conv4 = nn.Conv1d(128, 128, kernel_size=5)
        self.bn4 = nn.BatchNorm1d(128)

        self.pool = nn.MaxPool1d(kernel_size=2, stride=1)
        self.dropout = nn.Dropout(0.4) #prevents overfitting

        # Compute flatten size dynamically runs only for the first time to understand the inputsize
        with torch.no_grad():
            dummy = torch.zeros(1, 6, 69)
            out = self._forward_features(dummy)
            self.flattened_size = out.view(1, -1).size(1)

        # Use LayerNorm for fully connected layers instead of BatchNorm
        self.fc1 = nn.Linear(self.flattened_size + 33, 128)
        self.fc_ln = nn.LayerNorm(128) #normalise the because the input is real values
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 8)

        # He initialization
        #its a type of initilization that keeps variance of activation constant
        for m in self.modules():
            if isinstance(m, nn.Conv1d) or isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
   #forward propgation of those 414 features
    def _forward_features(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(x)
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool(x)
        x = self.dropout(x)
        return x
    #forward propgation with 33 extra handpicked features
    def forward(self, x, hand_feats):
        x = self._forward_features(x)
        x = x.view(x.size(0), -1)
        x = torch.cat((x, hand_feats), dim=1) #adding the features here
        x = F.relu(self.fc_ln(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# ---------------------------
# Helper: Load Data
# ---------------------------
def load_lines(file_path):
    with open(file_path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]
    print(f"Read {len(lines)} samples from {file_path}")
    return lines

# ---------------------------
# Early Stopping
# ---------------------------
#wait up to 15 epochs for improvemts in acc 
class EarlyStopping:
    def __init__(self, patience=15):
        self.patience = patience
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_acc):
        if self.best_score is None:
            self.best_score = val_acc
        elif val_acc <= self.best_score:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_acc
            self.counter = 0

# ---------------------------
# Main
# ---------------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_csv = "dataSet_withFeatures.csv"
    lines = load_lines(input_csv)

    sensor_scaler = StandardScaler()
    hand_scaler = StandardScaler()
    dataset_full = TactileVariableDataset(lines, sensor_scaler, hand_scaler, fit_scalers=True)

    n = len(dataset_full)
    train_len = int(0.7 * n)
    eval_len = int(0.15 * n)
    test_len = n - train_len - eval_len
    train_set, eval_set, test_set = random_split(dataset_full, [train_len, eval_len, test_len])

    batch_size = 32
    trainLoader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    evalLoader = DataLoader(eval_set, batch_size=batch_size, shuffle=False)
    testLoader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    print(f"Training: {len(train_set)}, Eval: {len(eval_set)}, Test: {len(test_set)}")

    model = CNN1DTactileNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    def lr_lambda(epoch):
        warmup_epochs = 10
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        else:
            return 0.5 * (1 + math.cos(math.pi * (epoch - warmup_epochs) / (250 - warmup_epochs)))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    early_stopping = EarlyStopping(patience=20)

    num_epochs = 250
    best_acc = 0.0

    train_acc_list = []
    val_acc_list = []

    # ---------------------------
    # Training Loop
    # ---------------------------
    for epoch in range(num_epochs):
        model.train()
        running_loss, correct, total = 0, 0, 0

        for sensor_data, hand_feats, labels in trainLoader:
            sensor_data, hand_feats, labels = sensor_data.to(device), hand_feats.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(sensor_data, hand_feats)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        model.eval()
        correct_eval, total_eval = 0, 0
        with torch.no_grad():
            for sensor_data, hand_feats, labels in evalLoader:
                sensor_data, hand_feats, labels = sensor_data.to(device), hand_feats.to(device), labels.to(device)
                outputs = model(sensor_data, hand_feats)
                _, preds = torch.max(outputs, 1)
                correct_eval += (preds == labels).sum().item()
                total_eval += labels.size(0)

        train_acc = correct / total
        val_acc = correct_eval / total_eval
        train_acc_list.append(train_acc)
        val_acc_list.append(val_acc)

        print(f"Epoch [{epoch+1}/{num_epochs}] | Loss: {running_loss/total:.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")
        scheduler.step()
        early_stopping(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_cnn_model.pth")

        if early_stopping.early_stop:
            print("Early stopping triggered")
            break

# ---------------------------
# Test phase
# ---------------------------
    model.load_state_dict(torch.load("best_cnn_model.pth"))
    model.eval()
    correct_test, total_test = 0, 0

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for sensor_data, hand_feats, labels in testLoader:
            sensor_data, hand_feats, labels = sensor_data.to(device), hand_feats.to(device), labels.to(device)
            outputs = model(sensor_data, hand_feats)
            _, preds = torch.max(outputs, 1)
            correct_test += (preds == labels).sum().item()
            total_test += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    test_acc = correct_test / total_test
    print(f"Test Accuracy: {test_acc:.4f}")

# ---------------------------
# Save Confusion Matrix as Relative Image
# ---------------------------

    labels_map = dataset_full.labels_map
    terrain_names = [name for name, idx in sorted(labels_map.items(), key=lambda x: x[1])]
    cm = confusion_matrix(all_labels, all_preds)

    # Convert to relative values (row-wise percentages)
    cm_relative = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(8,6))
    sns.heatmap(cm_relative, annot=True, fmt=".2f", cmap='Blues', xticklabels=terrain_names, yticklabels=terrain_names)
    plt.xlabel("Predicted Terrain")
    plt.ylabel("Actual Terrain")
    plt.title("CNN Tactile Classification Confusion Matrix (Relative)")
    plt.xticks(rotation=0)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig("confusion_matrix_relative.png")  # Save to file
    plt.close()

    # ---------------------------
    # Save Training Curve as Image
    # ---------------------------
    plt.figure(figsize=(8,5))
    plt.plot(range(1, len(train_acc_list)+1), train_acc_list, label='Train Accuracy')
    plt.plot(range(1, len(val_acc_list)+1), val_acc_list, label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training vs Validation Accuracy')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("training_accuracy_curve.png")  # Save to file
    plt.close()

    

if __name__ == "__main__":
    main()
