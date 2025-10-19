# -*- coding: UTF-8 -*-

import os, sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from AnimalSound import AnimalSound

if __name__ == "__main__":
    animal_sound = AnimalSound()

    if(sys.argv[1] == "-e"):
        csv_path = sys.argv[2]
        audio_path = sys.argv[3]
        animal_sound.evaluate(csv_path, audio_path, k_best=30)

    elif(sys.argv[1] == "-t"):
        csv_path = sys.argv[2]
        audio_path = sys.argv[3]
        
        df = pd.read_csv(csv_path)
        df['animal'] = df['name'].str.extract(r'^([A-Za-z]+)_')[0]
        
        le = LabelEncoder()
        df['label'] = le.fit_transform(df['animal'])
        
        feature_vectors = []
        labels = []
        
        print(f"Extraction des features...")
        for idx, row in df.iterrows():
            file_path = os.path.join(audio_path, row['name'])
            
            if idx % 50 == 0:
                print(f"  {idx+1}/{len(df)} fichiers")
            
            features = animal_sound.describe(file_path)
            if features is not None:
                feature_vectors.append(list(features.values()))
                labels.append(row['label'])
        
        animal_sound.train(np.array(feature_vectors), np.array(labels), k_best=30)
        
        from joblib import dump
        dump(le, "models/label_encoder.joblib")
        print("Entraînement terminé et modèles sauvegardés !")

    elif(sys.argv[1] == "-r"):
        in_audio_filename = sys.argv[2]
        
        from joblib import load
        le = load("models/label_encoder.joblib")
        
        animal, confidence = animal_sound.recognize(in_audio_filename, le)
        print(f"The recognized animal from ({in_audio_filename}) is : {animal} ({confidence}%)")

    else:
        print("Error ! wrong or no argument provided !")
