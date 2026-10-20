import json
import os
import pandas as pd

print("=== Reading StarterNotebook.ipynb ===")
nb_path = 'notebooks/StarterNotebook.ipynb'
if os.path.exists(nb_path):
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    for i, cell in enumerate(nb.get('cells', [])):
        source = ''.join(cell.get('source', []))
        if cell.get('cell_type') == 'markdown':
            print(f"\n[MD Cell {i}]")
            print(source.strip())
        elif cell.get('cell_type') == 'code' and source.strip():
            print(f"\n[Code Cell {i}]")
            print(source.strip())

print("\n=== Reading data_dictionary.csv ===")
dict_path = 'data/raw/data_dictionary.csv'
if os.path.exists(dict_path):
    df_dict = pd.read_csv(dict_path)
    print(f"Data dictionary shape: {df_dict.shape}")
    print(df_dict.head(20).to_string())

print("\n=== Reading SampleSubmission.csv ===")
sub_path = 'submissions/SampleSubmission.csv'
if os.path.exists(sub_path):
    df_sub = pd.read_csv(sub_path)
    print(f"SampleSubmission shape: {df_sub.shape}")
    print(df_sub.head())

print("\n=== Reading Train.csv and Test.csv basic info ===")
train_path = 'data/raw/Train.csv'
test_path = 'data/raw/Test.csv'
if os.path.exists(train_path):
    df_train_sample = pd.read_csv(train_path, nrows=5)
    print(f"Train columns ({len(df_train_sample.columns)} cols): {list(df_train_sample.columns)[:15]} ... {list(df_train_sample.columns)[-5:]}")
if os.path.exists(test_path):
    df_test_sample = pd.read_csv(test_path, nrows=5)
    print(f"Test columns ({len(df_test_sample.columns)} cols): {list(df_test_sample.columns)[:15]} ... {list(df_test_sample.columns)[-5:]}")
