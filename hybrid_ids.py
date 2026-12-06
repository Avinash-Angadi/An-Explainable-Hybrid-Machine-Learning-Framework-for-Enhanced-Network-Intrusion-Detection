#!/usr/bin/env python3


import os
import numpy as np
import pandas as pd
import pickle
import json
import shap
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    precision_recall_fscore_support, accuracy_score
)
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

MODELS_DIR = "models"
sns.set_style("darkgrid")

# SPEED OPTIMIZATION CONSTANTS
MAX_SMOTE_SAMPLES = 2000000  # Allow up to 2M after SMOTE
MAX_TRAINING_SAMPLES = 1500000  # Max samples for training (no downsampling)


# ============================================================
#  OPTIMIZED TRAINING PIPELINE
# ============================================================
def train_models(csv_files, save_dir="models/", rf_trees=150, epochs=10, test_size=0.2):
    """
    FAST training pipeline - optimized for speed
    """
    os.makedirs(save_dir, exist_ok=True)
    
    print("\n" + "="*70)
    print("⚡ FAST HYBRID IDS - TRAINING PIPELINE")
    print("="*70)
    print("🚀 Random Sampling: 500K rows per file!")
    
    # Load datasets with RANDOM sampling
    print("\n📂 STEP 1: Loading Datasets (Random Sampling)...")
    print("-" * 70)
    dfs = []
    rows_per_file = 500000  # 500K random samples per file
    
    total_files = len(csv_files)
    
    for file_idx, csv in enumerate(csv_files, 1):
        file_progress = (file_idx - 1) / total_files * 100
        print(f"\n   [{file_idx}/{total_files}] Loading: {os.path.basename(csv)} ({file_progress:.0f}% → {file_idx/total_files*100:.0f}%)")
        try:
            # Step 1: Get total row count
            print(f"      ⏳ Counting rows...")
            row_count = sum(1 for _ in open(csv, encoding="latin-1", errors="ignore")) - 1
            print(f"      ✓ Total rows in file: {row_count:,}")
            
            # Step 2: Random sample (or all if file is smaller)
            sample_size = min(rows_per_file, row_count)
            
            if row_count <= rows_per_file:
                # Load all rows if file is small
                print(f"      ⏳ Loading all rows (file smaller than 500K)...")
                df = pd.read_csv(csv, encoding="latin-1", engine="python", on_bad_lines="skip")
                print(f"      ✓ Loaded all {len(df):,} rows")
            else:
                # Random sampling for large files
                print(f"      ⏳ Randomly sampling {sample_size:,} rows from {row_count:,}...")
                skip_idx = np.random.choice(range(1, row_count + 1), 
                                           size=row_count - sample_size, 
                                           replace=False)
                df = pd.read_csv(csv, encoding="latin-1", engine="python", 
                               on_bad_lines="skip", skiprows=skip_idx)
                print(f"      ✓ Randomly sampled {len(df):,} rows")
            
            dfs.append(df)
        except Exception as e:
            print(f"      ✗ Error: {e}")
            continue
    
    if not dfs:
        raise ValueError("❌ No datasets loaded successfully!")
    
    df = pd.concat(dfs, ignore_index=True)
    print(f"\n✅ Combined Dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"⚡ Using random sampling from all files!")
    
    # Clean data
    print("\n🧹 STEP 2: Data Cleaning...")
    print("-" * 70)
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    print("   ✓ Data cleaned")
    
    # Detect label column
    print("\n🏷️  STEP 3: Label Detection...")
    print("-" * 70)
    possible_labels = ["Label", "label", "class", "Attack", "attack_cat"]
    label_col = None
    
    for c in df.columns:
        if c.strip() in possible_labels:
            label_col = c
            break
    
    if label_col is None:
        raise ValueError("Please rename label column to 'Label'")
    
    print(f"   ✓ Using label column: '{label_col}'")
    
    # Encode labels
    df[label_col] = df[label_col].astype(str).str.strip()
    le = LabelEncoder()
    df[label_col] = le.fit_transform(df[label_col])
    
    print(f"\n📊 Class Distribution:")
    class_counts = Counter(df[label_col])
    for label_id in sorted(class_counts.keys()):
        count = class_counts[label_id]
        pct = (count / len(df)) * 100
        bar = "█" * min(int(pct / 2), 40)
        print(f"   {le.classes_[label_id]:20s}: {count:7,d} ({pct:5.2f}%) {bar}")
    
    # Prepare features
    print("\n🔢 STEP 4: Feature Extraction...")
    print("-" * 70)
    features = df.select_dtypes(include=[np.number]).drop(columns=[label_col])
    X = features.values
    y = df[label_col].values
    feature_list = list(features.columns)
    
    print(f"   ✓ Total Features: {len(feature_list)}")
    
    # Train-Test Split
    print("\n✂️  STEP 5: Train/Test Split...")
    print("-" * 70)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    print(f"   → Training samples: {len(X_train):,}")
    print(f"   → Testing samples:  {len(X_test):,}")
    
    # Feature Scaling
    print("\n⚖️  STEP 6: Feature Scaling...")
    print("-" * 70)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("   ✓ Features normalized")
    
    # SMART SMOTE - Balanced expansion
    print("\n🔄 STEP 7: Smart Class Balancing (SMOTE)...")
    print("-" * 70)
    min_samples = min(Counter(y_train).values())
    k_neighbors = min(5, min_samples - 1)
    
    if k_neighbors < 1:
        print(f"   ⚠️  Skipping SMOTE (minority class too small: {min_samples} samples)")
        X_train_balanced = X_train_scaled
        y_train_balanced = y_train
    else:
        # Calculate smart sampling strategy
        max_class_size = max(Counter(y_train).values())
        
        # Don't oversample beyond the largest class
        target_per_class = min(max_class_size, MAX_SMOTE_SAMPLES // len(np.unique(y_train)))
        
        # Create balanced sampling strategy
        sampling_strategy = {}
        for class_id, count in Counter(y_train).items():
            if count < target_per_class * 0.8:  # Only balance if significantly smaller
                sampling_strategy[class_id] = int(target_per_class * 0.8)
        
        if sampling_strategy:
            print(f"   → Balancing minority classes...")
            smote = SMOTE(random_state=42, k_neighbors=k_neighbors, 
                         sampling_strategy=sampling_strategy)
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
            print(f"   → Before SMOTE: {len(X_train_scaled):,} samples")
            print(f"   → After SMOTE:  {len(X_train_balanced):,} samples")
            print(f"   ✓ Minority classes balanced")
        else:
            X_train_balanced = X_train_scaled
            y_train_balanced = y_train
            print(f"   ✓ Classes already balanced (no SMOTE needed)")
    
    # Only reduce if truly excessive
    if len(X_train_balanced) > MAX_TRAINING_SAMPLES:
        print(f"   ⚡ Dataset very large, sampling {MAX_TRAINING_SAMPLES:,} for speed")
        indices = np.random.choice(len(X_train_balanced), MAX_TRAINING_SAMPLES, replace=False)
        X_train_balanced = X_train_balanced[indices]
        y_train_balanced = y_train_balanced[indices]
    
    # Train Models (OPTIMIZED)
    print("\n" + "="*70)
    print("🤖 FAST MODEL TRAINING")
    print("="*70)
    print("📊 Progress tracking enabled\n")
    
    total_steps = 4  # RF, GB, LSTM, Meta
    current_step = 0
    
    # Model 1: Random Forest (Reduced trees)
    current_step += 1
    print(f"\n[{current_step}/{total_steps}] 🌲 Model 1: Random Forest (Optimized)")
    print("-" * 70)
    print(f"⏳ Training Random Forest with {rf_trees} trees...")
    print(f"📊 Overall Progress: {(current_step-1)/total_steps*100:.0f}% → {current_step/total_steps*100:.0f}%")
    
    rf = RandomForestClassifier(
        n_estimators=rf_trees,  # Reduced from 200
        max_depth=15,  # Reduced from 20
        min_samples_split=10,  # Increased for speed
        random_state=42,
        n_jobs=-1,
        class_weight='balanced',
        verbose=1  # Show progress
    )
    rf.fit(X_train_balanced, y_train_balanced)
    rf_pred = rf.predict(X_test_scaled)
    rf_proba = rf.predict_proba(X_test_scaled)
    
    print(f"\n   ⚡ Random Forest complete! ({current_step}/{total_steps} = {current_step/total_steps*100:.0f}%)")
    print_metrics(y_test, rf_pred, "Random Forest")
    
    # Model 2: Gradient Boosting (Optimized)
    current_step += 1
    print(f"\n[{current_step}/{total_steps}] 🚀 Model 2: Gradient Boosting (Optimized)")
    print("-" * 70)
    print(f"⏳ Training Gradient Boosting with 80 estimators...")
    print(f"📊 Overall Progress: {(current_step-1)/total_steps*100:.0f}% → {current_step/total_steps*100:.0f}%")
    
    gb = GradientBoostingClassifier(
        n_estimators=80,  # Reduced from 100
        max_depth=4,  # Reduced from 5
        learning_rate=0.15,  # Increased for faster convergence
        subsample=0.8,  # Added subsampling
        random_state=42,
        verbose=1  # Show progress
    )
    gb.fit(X_train_balanced, y_train_balanced)
    gb_pred = gb.predict(X_test_scaled)
    gb_proba = gb.predict_proba(X_test_scaled)
    
    print(f"\n   ⚡ Gradient Boosting complete! ({current_step}/{total_steps} = {current_step/total_steps*100:.0f}%)")
    print_metrics(y_test, gb_pred, "Gradient Boosting")
    
    # Model 3: LSTM (Simplified)
    current_step += 1
    print(f"\n[{current_step}/{total_steps}] 🧠 Model 3: LSTM Neural Network (Fast)")
    print("-" * 70)
    print(f"⏳ Training LSTM with {epochs} epochs...")
    print(f"📊 Overall Progress: {(current_step-1)/total_steps*100:.0f}% → {current_step/total_steps*100:.0f}%")
    
    X_train_lstm = X_train_balanced.reshape((X_train_balanced.shape[0], 1, X_train_balanced.shape[1]))
    X_test_lstm = X_test_scaled.reshape((X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))
    
    # Simplified LSTM architecture
    lstm = tf.keras.models.Sequential([
        tf.keras.layers.LSTM(64, input_shape=(1, X_train_balanced.shape[1])),  # Reduced from 128
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation="relu"),  # Reduced from 64
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(len(np.unique(y)), activation="softmax")
    ])
    
    lstm.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.002),  # Increased for speed
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=3, restore_best_weights=True  # Reduced patience
    )
    
    # Custom callback for epoch progress
    class ProgressCallback(tf.keras.callbacks.Callback):
        def __init__(self, total_epochs):
            super().__init__()
            self.total_epochs = total_epochs
            
        def on_epoch_end(self, epoch, logs=None):
            progress = (epoch + 1) / self.total_epochs * 100
            print(f"      📊 Epoch {epoch+1}/{self.total_epochs} complete ({progress:.0f}%) - "
                  f"loss: {logs['loss']:.4f}, acc: {logs['accuracy']:.4f}")
    
    print(f"   Starting LSTM training ({epochs} epochs with early stopping)...")
    history = lstm.fit(
        X_train_lstm, y_train_balanced,
        validation_split=0.15,  # Reduced validation split
        epochs=epochs,  # Reduced epochs
        batch_size=256,  # Increased batch size
        callbacks=[early_stop, ProgressCallback(epochs)],
        verbose=0
    )
    
    lstm_pred = np.argmax(lstm.predict(X_test_lstm, verbose=0), axis=1)
    lstm_proba = lstm.predict(X_test_lstm, verbose=0)
    
    print(f"\n   ⚡ LSTM complete! ({current_step}/{total_steps} = {current_step/total_steps*100:.0f}%)")
    print_metrics(y_test, lstm_pred, "LSTM")
    
    # Model 4: Ensemble Meta-Learner
    current_step += 1
    print(f"\n[{current_step}/{total_steps}] 🎯 Model 4: Meta-Learner (Fast)")
    print("-" * 70)
    print(f"⏳ Training meta-classifier...")
    print(f"📊 Overall Progress: {(current_step-1)/total_steps*100:.0f}% → {current_step/total_steps*100:.0f}%")
    
    # Sample training data for meta-learner if too large
    meta_train_size = min(50000, len(X_train_scaled))
    if meta_train_size < len(X_train_scaled):
        meta_indices = np.random.choice(len(X_train_scaled), meta_train_size, replace=False)
        X_train_meta = X_train_scaled[meta_indices]
        y_train_meta = y_train[meta_indices]
    else:
        X_train_meta = X_train_scaled
        y_train_meta = y_train
    
    rf_proba_train = rf.predict_proba(X_train_meta)
    gb_proba_train = gb.predict_proba(X_train_meta)
    X_train_lstm_meta = X_train_meta.reshape((X_train_meta.shape[0], 1, X_train_meta.shape[1]))
    lstm_proba_train = lstm.predict(X_train_lstm_meta, verbose=0)
    
    meta_train = np.column_stack([rf_proba_train, gb_proba_train, lstm_proba_train])
    meta_test = np.column_stack([rf_proba, gb_proba, lstm_proba])
    
    meta_clf = LogisticRegression(max_iter=500, random_state=42, verbose=1)  # Added verbose
    meta_clf.fit(meta_train, y_train_meta)
    
    ensemble_pred = meta_clf.predict(meta_test)
    ensemble_proba = meta_clf.predict_proba(meta_test)
    
    print(f"\n   ⚡ Meta-Learner complete! ({current_step}/{total_steps} = {current_step/total_steps*100:.0f}%)")
    print(f"   🎉 ALL MODELS TRAINED!")
    print_metrics(y_test, ensemble_pred, "Ensemble")
    
    # Save models
    print("\n" + "="*70)
    print("💾 SAVING MODELS")
    print("="*70)
    
    pickle.dump(rf, open(os.path.join(save_dir, "rf_model.pkl"), "wb"))
    print("   ✓ Random Forest saved")
    
    pickle.dump(gb, open(os.path.join(save_dir, "gb_model.pkl"), "wb"))
    print("   ✓ Gradient Boosting saved")
    
    lstm.save(os.path.join(save_dir, "lstm_model.h5"))
    print("   ✓ LSTM saved")
    
    pickle.dump(meta_clf, open(os.path.join(save_dir, "meta_clf.pkl"), "wb"))
    print("   ✓ Meta-Learner saved")
    
    pickle.dump(scaler, open(os.path.join(save_dir, "scaler.pkl"), "wb"))
    print("   ✓ Scaler saved")
    
    pickle.dump(le, open(os.path.join(save_dir, "label_encoder.pkl"), "wb"))
    print("   ✓ Label Encoder saved")
    
    # Save metadata
    normal_label_candidates = ["BENIGN", "benign", "normal", "Normal"]
    normal_id = 0
    for candidate in normal_label_candidates:
        if candidate in le.classes_:
            normal_id = int(le.transform([candidate])[0])
            break
    
    meta = {
        "normal_id": normal_id,
        "classes": le.classes_.tolist(),
        "n_features": len(feature_list),
        "train_samples": len(X_train),
        "test_samples": len(X_test)
    }
    pickle.dump(meta, open(os.path.join(save_dir, "meta.pkl"), "wb"))
    print("   ✓ Metadata saved")
    
    with open(os.path.join(save_dir, "feature_list.json"), "w") as f:
        json.dump(feature_list, f)
    print("   ✓ Feature list saved")
    
    np.save(os.path.join(save_dir, "label_classes.npy"), le.classes_)
    print("   ✓ Label classes saved")
    
    # Generate visualizations (fast mode)
    print("\n📊 Generating visualizations...")
    generate_visualizations_fast(y_test, rf_pred, gb_pred, lstm_pred, ensemble_pred, 
                                 le.classes_, save_dir)
    print("   ✓ Visualizations saved")
    
    # Save metrics
    metrics = {
        "rf": calculate_all_metrics(y_test, rf_pred, rf_proba),
        "gb": calculate_all_metrics(y_test, gb_pred, gb_proba),
        "lstm": calculate_all_metrics(y_test, lstm_pred, lstm_proba),
        "ensemble": calculate_all_metrics(y_test, ensemble_pred, ensemble_proba)
    }
    
    with open(os.path.join(save_dir, "evaluation_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("   ✓ Metrics saved")
    
    print("\n" + "="*70)
    print("⚡ FAST TRAINING COMPLETE!")
    print("="*70)
    print(f"\n📁 All models saved in: {save_dir}")
    print(f"🎯 Best Model: Ensemble (Accuracy: {metrics['ensemble']['accuracy']:.4f})")
    print(f"📊 F1-Score: {metrics['ensemble']['f1_weighted']:.4f}")
    print(f"\n⚡ Training optimized for speed!")
    print(f"✅ Ready for prediction! Run: python app.py")
    
    return {
        "saved": True,
        "save_dir": save_dir,
        "metrics": metrics,
        "features": feature_list,
        "classes": meta["classes"]
    }


def print_metrics(y_true, y_pred, model_name):
    """Print formatted metrics"""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    accuracy = accuracy_score(y_true, y_pred)
    
    print(f"   📊 {model_name} Performance:")
    print(f"      • Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"      • Precision: {precision:.4f}")
    print(f"      • Recall:    {recall:.4f}")
    print(f"      • F1-Score:  {f1:.4f}")


def calculate_all_metrics(y_true, y_pred, y_proba):
    """Calculate comprehensive metrics"""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1_weighted": float(f1)
    }


def generate_visualizations_fast(y_test, rf_pred, gb_pred, lstm_pred, ensemble_pred, 
                                 classes, save_dir):
    """Generate visualizations (fast mode - smaller images)"""
    
    # Confusion Matrices (smaller)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    models = [
        ("Random Forest", rf_pred),
        ("Gradient Boosting", gb_pred),
        ("LSTM", lstm_pred),
        ("Ensemble", ensemble_pred)
    ]
    
    for idx, (name, pred) in enumerate(models):
        ax = axes[idx // 2, idx % 2]
        cm = confusion_matrix(y_test, pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False)
        ax.set_title(f'{name}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Predicted', fontsize=10)
        ax.set_ylabel('Actual', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrices.png"), dpi=100, bbox_inches='tight')
    plt.close()
    
    # Model Comparison
    metrics_data = {
        'RF': calculate_all_metrics(y_test, rf_pred, None),
        'GB': calculate_all_metrics(y_test, gb_pred, None),
        'LSTM': calculate_all_metrics(y_test, lstm_pred, None),
        'Ensemble': calculate_all_metrics(y_test, ensemble_pred, None)
    }
    
    df_metrics = pd.DataFrame(metrics_data).T
    
    fig, ax = plt.subplots(figsize=(10, 5))
    df_metrics[['accuracy', 'precision', 'recall', 'f1_weighted']].plot(
        kind='bar', ax=ax, color=['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
    )
    ax.set_title('Model Performance', fontsize=14, fontweight='bold')
    ax.set_xlabel('Models')
    ax.set_ylabel('Score')
    ax.legend(['Accuracy', 'Precision', 'Recall', 'F1-Score'], fontsize=9)
    ax.set_ylim([0, 1.0])
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "model_comparison.png"), dpi=100, bbox_inches='tight')
    plt.close()


# ============================================================
#  PREDICTION PIPELINE (UNCHANGED - Already Fast)
# ============================================================
def predict_on_csv(csv_path, attack_ratio_threshold=0.10):
    """
    Complete prediction pipeline with explainability
    """
    
    print("\n" + "="*70)
    print("🔮 PREDICTION PIPELINE")
    print("="*70)
    
    # Load models
    print("\n📥 Loading models...")
    rf = pickle.load(open(os.path.join(MODELS_DIR, "rf_model.pkl"), "rb"))
    gb = pickle.load(open(os.path.join(MODELS_DIR, "gb_model.pkl"), "rb"))
    lstm = tf.keras.models.load_model(os.path.join(MODELS_DIR, "lstm_model.h5"))
    meta_clf = pickle.load(open(os.path.join(MODELS_DIR, "meta_clf.pkl"), "rb"))
    scaler = pickle.load(open(os.path.join(MODELS_DIR, "scaler.pkl"), "rb"))
    encoder = pickle.load(open(os.path.join(MODELS_DIR, "label_encoder.pkl"), "rb"))
    meta = pickle.load(open(os.path.join(MODELS_DIR, "meta.pkl"), "rb"))
    
    with open(os.path.join(MODELS_DIR, "feature_list.json"), "r") as f:
        feature_list = json.load(f)
    
    print("   ✓ All models loaded")
    
    normal_id = meta["normal_id"]
    classes = meta["classes"]
    
    # Load data
    print(f"\n📊 Loading test data...")
    df_original = pd.read_csv(csv_path, encoding="latin-1", engine="python", on_bad_lines="skip")
    df_original = df_original.replace([np.inf, -np.inf], np.nan).fillna(0)
    
    print(f"   ✓ Loaded {len(df_original):,} packets")
    
    df = df_original[feature_list]
    X = scaler.transform(df.values)
    
    # Predictions
    print("\n🔮 Running ensemble predictions...")
    rf_proba = rf.predict_proba(X)
    gb_proba = gb.predict_proba(X)
    
    X_lstm = X.reshape((X.shape[0], 1, X.shape[1]))
    lstm_proba = lstm.predict(X_lstm, verbose=0)
    
    meta_features = np.column_stack([rf_proba, gb_proba, lstm_proba])
    ensemble_proba = meta_clf.predict_proba(meta_features)
    ensemble_pred = meta_clf.predict(meta_features)
    
    p_attack = 1 - ensemble_proba[:, normal_id]
    pred_attack = (ensemble_pred != normal_id).astype(int)
    
    attack_ratio = float(pred_attack.mean())
    status = "🔴 Under Attack" if attack_ratio >= attack_ratio_threshold else "🟢 System Safe"
    
    print(f"   ✓ Predictions complete")
    print(f"   → Status: {status}")
    print(f"   → Attack Ratio: {attack_ratio*100:.2f}%")
    
    # SHAP Explainability (Fast)
    print("\n📊 Generating SHAP explanations...")
    try:
        explainer = shap.TreeExplainer(rf)
        sample_size = min(300, len(X))  # Reduced sample size
        sample_indices = np.random.choice(len(X), sample_size, replace=False)
        X_sample = X[sample_indices]
        
        shap_values = explainer.shap_values(X_sample)
        
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_sample, feature_names=feature_list, 
                         plot_type="bar", show=False, max_display=12)
        plt.title('Top Features', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(MODELS_DIR, "shap_summary.png"), dpi=100, bbox_inches='tight')
        plt.close()
        
        print("   ✓ SHAP visualizations generated")
    except Exception as e:
        print(f"   ⚠️  SHAP error: {e}")
        shap_values = None
    
    # Suspicious packets
    print("\n🕵️  Analyzing suspicious packets...")
    suspicious_rows = []
    attack_indices = np.where(pred_attack == 1)[0]
    
    if len(attack_indices) > 0:
        top_suspicious_idx = sorted(attack_indices, key=lambda i: p_attack[i], reverse=True)[:100]
        
        for idx in top_suspicious_idx:
            row_dict = df_original.iloc[idx].to_dict()
            row_dict["hybrid_score"] = float(p_attack[idx])
            row_dict["predicted_class"] = classes[ensemble_pred[idx]]
            row_dict["confidence"] = float(ensemble_proba[idx].max())
            
            if shap_values is not None and idx in sample_indices:
                sample_idx = np.where(sample_indices == idx)[0][0]
                row_shap = shap_values[sample_idx] if len(shap_values.shape) == 2 else shap_values[ensemble_pred[idx]][sample_idx]
                
                top_feature_indices = np.argsort(np.abs(row_shap))[-3:][::-1]  # Top 3 only
                anomalies = []
                for feat_idx in top_feature_indices:
                    anomalies.append({
                        'feature': feature_list[feat_idx],
                        'value': float(X[idx, feat_idx]),
                        'impact': float(row_shap[feat_idx])
                    })
                row_dict["anomalies"] = anomalies
            
            suspicious_rows.append(row_dict)
        
        print(f"   ✓ Found {len(suspicious_rows)} suspicious packets")
    
    # Attack distribution
    attack_type_dist = {}
    if len(attack_indices) > 0:
        attack_predictions = ensemble_pred[attack_indices]
        for class_id in np.unique(attack_predictions):
            if class_id != normal_id:
                count = np.sum(attack_predictions == class_id)
                attack_type_dist[classes[class_id]] = int(count)
    
    confidence_scores = ensemble_proba.max(axis=1)
    avg_confidence = float(confidence_scores.mean())
    low_confidence_count = int(np.sum(confidence_scores < 0.7))
    
    print("\n" + "="*70)
    print("✅ ANALYSIS COMPLETE")
    print("="*70 + "\n")
    
    return {
        "status": status,
        "attack_ratio": attack_ratio,
        "threshold": attack_ratio_threshold,
        "total_packets": len(X),
        "malicious_packets": int(pred_attack.sum()),
        "attack_types": attack_type_dist,
        "avg_confidence": avg_confidence,
        "low_confidence_count": low_confidence_count,
        "suspicious_rows": suspicious_rows,
        "shap_summary": "shap_summary.png"
    }