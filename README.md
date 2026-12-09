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

## Notes

- The preprocessing notebook saves the data as 'complete_audio_df_2.pkl' (for testing), while the training scripts use 'complete_audio_df.pkl'. Rename the file or update 'PKL_PATH'.
- File paths may need to be changed depending on where the code is being run.
- All data files were created to avoid unnecessary computation time rescanning the whole database and serve as checkpoints throughout the data cleaning process.
- The notebooks also contain additional graphs and visualizations which were omitted from the report due to limited space.
