# -*- coding: UTF-8 -*-

from os import path, mkdir
from joblib import dump, load

import numpy as np
import pandas as pd
import librosa
import librosa.display
from scipy.stats import skew, kurtosis
import pywt
from scipy.signal import butter, filtfilt
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
import warnings
warnings.filterwarnings('ignore')


class AnimalSound:
    def __init__(self):
        print("-- Start --")
        
        self.sr = 22050
        self.n_mfcc = 13

    def __load_and_preprocess_audio(self, file_path, sr=22050, duration=None, apply_filtering=True, 
                                   apply_denoising=True, trim_silence=True):
        try:
            y, sr_original = librosa.load(file_path, sr=sr, duration=duration)
            
            if y is None or len(y) == 0:
                return None, None
            
            if trim_silence:
                y_trimmed, _ = librosa.effects.trim(y, top_db=20)
                y = y_trimmed
            
            if apply_filtering:
                y_filtered = librosa.effects.preemphasis(y) 
                nyquist = sr / 2
                low_freq = 20 / nyquist
                high_freq = 8000 / nyquist
                b, a = butter(5, [low_freq, high_freq], btype='band')
                y = filtfilt(b, a, y_filtered)
            
            if apply_denoising:
                noise_sample_length = min(int(0.5 * sr), len(y) // 4)
                noise_profile = y[:noise_sample_length]
                D = librosa.stft(y)
                D_noise = librosa.stft(noise_profile)
                noise_magnitude = np.mean(np.abs(D_noise), axis=1, keepdims=True)
                
                magnitude = np.abs(D)
                phase = np.angle(D)
                
                magnitude_denoised = np.maximum(magnitude - 1.5 * noise_magnitude, 0.0)
                
                D_denoised = magnitude_denoised * np.exp(1j * phase)
                y = librosa.istft(D_denoised)
            
            y = librosa.util.normalize(y)
            
            if len(y) == 0:
                return None, None
            
            return y, sr
            
        except Exception as e:
            print(f"Erreur lors du traitement de {file_path}: {e}")
            return None, None

    def __extract_features(self, file_path, sr=22050, n_mfcc=13):
        features = {}
        
        try:
            y, sr = self.__load_and_preprocess_audio(file_path, sr=sr)
            if y is None:
                return None
            
            features['zcr_mean'] = np.mean(librosa.feature.zero_crossing_rate(y))
            features['zcr_std'] = np.std(librosa.feature.zero_crossing_rate(y))
            features['energy_mean'] = np.mean(librosa.feature.rms(y=y))
            features['energy_std'] = np.std(librosa.feature.rms(y=y))
            
            spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
            features['spectral_centroid_mean'] = np.mean(spectral_centroids)
            features['spectral_centroid_std'] = np.std(spectral_centroids)
            
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
            features['spectral_bandwidth_mean'] = np.mean(spectral_bandwidth)
            features['spectral_bandwidth_std'] = np.std(spectral_bandwidth)
            
            spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
            features['spectral_rolloff_mean'] = np.mean(spectral_rolloff)
            features['spectral_rolloff_std'] = np.std(spectral_rolloff)
            
            spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
            for i in range(spectral_contrast.shape[0]):
                features[f'spectral_contrast_{i}_mean'] = np.mean(spectral_contrast[i])
            
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
            for i in range(n_mfcc):
                features[f'mfcc_{i}_mean'] = np.mean(mfccs[i])
                features[f'mfcc_{i}_std'] = np.std(mfccs[i])
                features[f'mfcc_{i}_skew'] = skew(mfccs[i])
                features[f'mfcc_{i}_kurtosis'] = kurtosis(mfccs[i])
            
            chroma = librosa.feature.chroma_stft(y=y, sr=sr)
            features['chroma_mean'] = np.mean(chroma)
            features['chroma_std'] = np.std(chroma)
            
            mel_spectrogram = librosa.feature.melspectrogram(y=y, sr=sr)
            features['mel_mean'] = np.mean(mel_spectrogram)
            features['mel_std'] = np.std(mel_spectrogram)
            
            fft = np.fft.fft(y)
            magnitude = np.abs(fft)
            features['fft_mean'] = np.mean(magnitude)
            features['fft_std'] = np.std(magnitude)
            features['fft_max'] = np.max(magnitude)
            
            coeffs = pywt.wavedec(y, 'db4', level=4)
            for i, coeff in enumerate(coeffs):
                features[f'wavelet_level_{i}_mean'] = np.mean(np.abs(coeff))
                features[f'wavelet_level_{i}_std'] = np.std(coeff)
                features[f'wavelet_level_{i}_energy'] = np.sum(coeff**2)
            
            features['amplitude_mean'] = np.mean(np.abs(y))
            features['amplitude_std'] = np.std(y)
            features['amplitude_skew'] = skew(y)
            features['amplitude_kurtosis'] = kurtosis(y)
            
            return features
            
        except Exception as e:
            print(f"Erreur d'extraction pour {file_path}: {e}")
            return None

    def __test(self, X_test, y_test, scaler, selector, clf):
        X_test_scaled = scaler.transform(X_test)
        X_test_selected = selector.transform(X_test_scaled)
        
        y_pred = clf.predict(X_test_selected)
        
        conf_mat = confusion_matrix(y_test, y_pred)
        accuracy = np.mean(y_pred == y_test)
        
        return accuracy, conf_mat

    def __mean_conf_mat(self, conf_mats, class_names):
        conf_mat = np.zeros(conf_mats[0].shape)

        for element in conf_mats:
            for i in range(conf_mats[0].shape[0]):
                for j in range(conf_mats[0].shape[0]):
                    conf_mat[i][j] += element[i][j]

        conf_mat = conf_mat.astype('float') / conf_mat.sum(axis=1)[:, np.newaxis]

        for idx in range(len(class_names)):
            for jdx in range(len(class_names)):
                conf_mat[idx][jdx] = "%0.2f" % (conf_mat[idx][jdx] * 100)

        return conf_mat.tolist()

    def preprocess(self, in_audio_filename):
        y, sr = self.__load_and_preprocess_audio(in_audio_filename, sr=self.sr)
        return y, sr

    def describe(self, in_audio_filename):
        features = self.__extract_features(in_audio_filename, sr=self.sr, n_mfcc=self.n_mfcc)
        return features

    def train(self, in_train_data, in_train_labels, k_best=30, save=True):
        self.k_best = k_best
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(in_train_data)
        
        k_best_value = min(k_best, X_scaled.shape[1])
        selector = SelectKBest(score_func=f_classif, k=k_best_value)
        X_selected = selector.fit_transform(X_scaled, in_train_labels)
        
        clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        clf.fit(X_selected, in_train_labels)
        
        if save:
            if not path.exists("models"):
                mkdir("models")
            
            dump(scaler, "models/scaler.joblib")
            dump(selector, "models/selector.joblib")
            dump(clf, "models/clf.joblib")
        else:
            return scaler, selector, clf

    def recognize(self, in_audio_filename, le):
        features = self.describe(in_audio_filename)
        
        if features is None:
            return None, None
        
        feature_vector = np.array(list(features.values())).reshape(1, -1)
        
        scaler = load("models/scaler.joblib")
        selector = load("models/selector.joblib")
        clf = load("models/clf.joblib")
        
        feature_vector_scaled = scaler.transform(feature_vector)
        feature_vector_selected = selector.transform(feature_vector_scaled)
        
        predicted_label = clf.predict(feature_vector_selected)[0]
        confidence = "%0.2f" % (max(clf.predict_proba(feature_vector_selected)[0]) * 100)
        
        predicted_animal = le.inverse_transform([predicted_label])[0]
        
        return predicted_animal, confidence

    def evaluate(self, csv_path, audio_path, k_best=30):
        df = pd.read_csv(csv_path)
        
        df['animal'] = df['name'].str.extract(r'^([A-Za-z]+)_')[0]
        
        le = LabelEncoder()
        df['label'] = le.fit_transform(df['animal'])
        class_names = le.classes_
        
        feature_vectors = []
        labels = []
        
        print(f"Extraction des features...")
        for idx, row in df.iterrows():
            file_path = path.join(audio_path, row['name'])
            
            if idx % 50 == 0:
                print(f"  {idx+1}/{len(df)} fichiers")
            
            features = self.describe(file_path)
            if features is not None:
                feature_vectors.append(list(features.values()))
                labels.append(row['label'])
        
        X = np.array(feature_vectors)
        y = np.array(labels)
        
        print(f"\nValidation croisée 10-fold...")
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        k_folds = skf.split(X, y)
        
        accuracy_vect = []
        conf_mat_vect = []
        
        for fold_idx, (train_index, test_index) in enumerate(k_folds):
            print(f"  Fold {fold_idx + 1}/10")
            scaler, selector, clf = self.train(
                X[train_index],
                y[train_index],
                k_best,
                save=False
            )
            accuracy, conf_mat = self.__test(
                X[test_index],
                y[test_index],
                scaler,
                selector,
                clf
            )
            
            accuracy_vect.append(accuracy)
            conf_mat_vect.append(conf_mat)
        
        accuracy = "%0.2f" % ((float(sum(accuracy_vect)) / len(accuracy_vect)) * 100)
        conf_mat = self.__mean_conf_mat(np.array(conf_mat_vect), class_names)
        
        print(f"\nAccuracy -> {accuracy}%")
        print("-> Confusion matrix <-")
        print(list(class_names))
        for idx in range(len(class_names)):
            print(conf_mat[idx])

    def __del__(self):
        print("-- End --")
