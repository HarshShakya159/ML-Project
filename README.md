# ML-Project

## Project Files

- 'complete_audio.ipynb' - Data preprocessing and MFCC extraction
- 'train.py' - Original Transformer
- 'train_v2.py' - Transformer trained using the preprocessed data
- 'train_v3.py' - Smaller Transformer tested for overfitting
- 'CSC413_Project.ipynb' - Model training and evaluation
- 'organized_metadata_v1.csv' Initial metadata containing all labels from the file
- 'complete_audio_df.pkl' [1GB] (cannot be uploaded to github) Complete and final audio metadata 
- 'all_file_paths.pkl' Used for extract_audio_features(), it's to save time not rescanning the RAVDESS dataset [Approx 26GB]

## Google Drive

The dataset, model weights, training results, graphs and confusion matrices can be found below:

https://drive.google.com/drive/folders/1ujN27SA-JRocMrYhs559KhdcsWbSRtfx?usp=drive_link

## DATA

### Source

- The 3 dataset files used for this project are listed first, 1 CSV and 2 pkl files.
- The dataset used in this project is from the RAVDESS database of Emotional Speech and Song obtained from Kaggle.
- Our model only considers the Audio-only portion of the dataset of 2,452 recordings from 24 professional actors (odd=male, even=female)
- They either sing or speak two statements: "Kids are talking by the door" and "Dogs are sitting by the door".
- The initial metadata "organized_metadata_v1.csv" contains [filename, filepath, chanenel, emotion, emotion_id, intensity, intensity_id, statement, actor]
- We only use 2,452 .wav files from the dataset.

| Emotion | Speech | Song | Total |
|---|---|---|---|
| Neutral | 96 | 92 | 188 |
| Calm | 192 | 184 | 376 |
| Happy | 192 | 184 | 376 |
| Sad | 192 | 184 | 376 |
| Angry | 192 | 184 | 376 |
| Fearful | 192 | 184 | 376 |
| Surprised | 192 | 0 | 192 |
| Disgust | 192 | 0 | 192 |
| **Total** | **1,440** | **1,012** | **2,452** |

### Data Transformation
- We trimmed the silence from each recording and converted it into a sequence of 13 MFCCs (16 kHz, window 2,048, hop 512).
- We then normalized the MFCCs using the training set's mean and standard deviation, and zero-padded each batch to its longest sequence with a mask so the model ignored the padding
- We did not use Data augmentation
### Data split
- We split the data by actor (seed 100) into 18 training, 3 validation and 3 test actors (1,828, 312 and 312 recordings), so that no speaker appeared in more than one set.

## Training

![Training Curves](large_training_metrics.png)

Hyperparameters are adjusted through experimentation to identify configurations that provide the best validation performance. Different configurations are evaluated using validation loss and accuracy for both emotion and intensity classification. The final configuration is selected based on its overall validation performance across both tasks.

## Results

For emotion classification, the model achieved a test accuracy of 59.29%. For emotional intensity, the model achieved an accuracy of 77.56%.

![Confusion Matrix](confusion_matrices.png)

The confusion matrix in provides a more detailed breakdown of the emotion classification performance for each emotion category. Overall, the model performed particularly well on the angry, sad, and happy emotions.  

For speech emotion classification, the model achieved its strongest results on calm and angry emotions, while the model performed poorly for fearful and disgust. For song, the model has good performance on happy and sad emotions, while the model performed poorly on calm and fearful emotions.

## Authors

### Harsh Shakya
- Worked on data preprocessing and MFCC extraction.

### Edward Lie
- Worked on model implementation and tuning.

### Sameer Hidery
- Worked on the main Transformer implementation.

### Temirali
- Worked on Model 3 to reduce overfitting.

### All authors worked on the report


## Ethical Considerations
- Good results on acted recordings do not show that the model can reliably recognize emotions in real situations, and if its predictions were used to judge people in job interviews, schools or workplaces, mistakes could lead to unfair treatment. Our model predicts the emotion and intensity expressed in a recording, not what someone actually feels, so its limitations should be stated clearly and its outputs should not be the sole basis for decisions about people.
- Our training data includes 24 actors speaking Western English with North American accents and does not contain genuine emotions which the model may not generalize well to different accents, languages, and speaking dialect.


## Notes

- The preprocessing notebook saves the data as 'complete_audio_df_2.pkl' (for testing), while the training scripts use 'complete_audio_df.pkl'. Rename the file or update 'PKL_PATH'.
- File paths may need to be changed depending on where the code is being run.
- All data files were created to avoid unnecessary computation time rescanning the whole database and serve as checkpoints throughout the data cleaning process.
- The notebooks also contain additional graphs and visualizations which were omitted from the report due to limited space.
