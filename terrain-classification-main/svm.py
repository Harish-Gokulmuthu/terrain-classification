import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report,confusion_matrix
from sklearn.model_selection import train_test_split
import seaborn as sns
import matplotlib.pyplot as plt

def load_variable_feature_csv(file_path):
    features_list = []
    labels_list = []

    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.rsplit(',', 1)  # split by last comma
            if len(parts) != 2:
                continue
            features_str, label = parts
            features = list(map(float, features_str.split(',')))
            features_list.append(features)
            labels_list.append(label.strip())
    return features_list, labels_list

def pad_features(features_list):
    # Pad feature vectors with zeros to have equal length
    max_length = max(len(f) for f in features_list)
    padded_features = np.array([f + [0]*(max_length - len(f)) for f in features_list])
    return padded_features

def label_to_int(labels):
    classes = sorted(list(set(labels)))
    class_to_idx = {c:i for i, c in enumerate(classes)}
    labels_int = np.array([class_to_idx[l] for l in labels])
    return labels_int, class_to_idx


def train_evaluate_svm(features, labels, class_map):
    # Split into 70% train, 30% test
    X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.3, random_state=42, stratify=labels)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    svm = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
    svm.fit(X_train_scaled, y_train)

    y_pred = svm.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    print(f"SVM Test Accuracy: {acc*100:.2f}%")
    print("Classification Report:\n", report)

    # ---------------------------
    # Confusion Matrix (relative)
    # ---------------------------
    cm = confusion_matrix(y_test, y_pred)
    cm_relative = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    labels_names = [c for c, idx in sorted(class_map.items(), key=lambda x: x[1])]

    plt.figure(figsize=(8,6))
    sns.heatmap(cm_relative, annot=True, fmt=".2f", cmap='Blues', xticklabels=labels_names, yticklabels=labels_names)
    plt.xlabel("Predicted Terrain")
    plt.ylabel("Actual Terrain")
    plt.title("SVM Confusion Matrix (Relative)")
    plt.xticks(rotation=0)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig("svm_confusion_matrix_relative.png")  # Save to file
    plt.close()

    

def main():
    input_csv = "dataSet_withFeatures.csv"
    features_list, labels_list = load_variable_feature_csv(input_csv)
    features = pad_features(features_list)
    labels_int, class_map = label_to_int(labels_list)
    print("Class mapping:", class_map)

    train_evaluate_svm(features, labels_int,class_map)

if __name__ == "__main__":
    main()
