# src/train.py

import pandas as pd
import xgboost as xgb
# Diğer .py dosyamızdan fonksiyonu import ediyoruz
from prepare_data import prepare_data

print("Veri hazırlama süreci başlıyor...")

TRAIN_PATH = '../data/train.csv'
TEST_PATH = '../data/test.csv'

train_processed = prepare_data(TRAIN_PATH)
test_processed = prepare_data(TEST_PATH)

duration_threshold = train_processed['session_duration_minutes'].quantile(0.98)
train_processed['session_duration_minutes'] = train_processed['session_duration_minutes'].clip(
    upper=duration_threshold)
test_processed['session_duration_minutes'] = test_processed['session_duration_minutes'].clip(
    upper=duration_threshold)

y_train = train_processed['session_value']
X_train_full = train_processed.drop(columns=['session_value'])
X_test_full = test_processed.reindex(
    columns=X_train_full.columns, fill_value=0)

print("Veri hazırlama tamamlandı.")

final_model = xgb.XGBRegressor(random_state=42)
print("Final model eğitiliyor...")
final_model.fit(X_train_full, y_train)
print("Eğitim tamamlandı.")

test_predictions = final_model.predict(X_test_full)
test_predictions[test_predictions < 0] = 0

submission_df = pd.DataFrame(
    {'user_session': X_test_full.index, 'session_value': test_predictions})
submission_df.to_csv('../submission_final.csv', index=False)

print("\nGönderim dosyası 'submission_final.csv' olarak başarıyla oluşturuldu!")
