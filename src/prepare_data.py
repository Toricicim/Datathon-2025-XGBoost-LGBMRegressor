import pandas as pd
import numpy as np


def prepare_data(df_path):
    df = pd.read_csv(df_path)
    df['event_time'] = pd.to_datetime(df['event_time'])

    session_counts = df.groupby(
        ['user_session', 'event_type']).size().unstack(fill_value=0)
    session_counts.columns = [f'{col}_count' for col in session_counts.columns]

    session_features_agg = df.groupby('user_session').agg(
        session_start_time=('event_time', 'min'),
        session_end_time=('event_time', 'max'),
        distinct_products_viewed=('product_id', 'nunique')
    )

    session_features_agg['session_duration_minutes'] = (
        session_features_agg['session_end_time'] - session_features_agg['session_start_time']).dt.total_seconds() / 60
    session_features_agg['session_start_hour'] = session_features_agg['session_start_time'].dt.hour
    session_features_agg['session_day_of_week'] = session_features_agg['session_start_time'].dt.day_name()
    hour_bins = [-1, 5, 11, 17, 23]
    hour_labels = ['Gece', 'Sabah', 'Öğlen', 'Akşam']
    session_features_agg['session_day_part'] = pd.cut(
        session_features_agg['session_start_hour'], bins=hour_bins, labels=hour_labels, right=True)

    processed_df = session_counts.join(session_features_agg)

    if 'session_value' in df.columns:
        session_values = df.groupby('user_session')['session_value'].first()
        processed_df = processed_df.join(session_values)

    processed_df = processed_df.drop(
        columns=['session_start_time', 'session_end_time', 'session_start_hour'])
    processed_df = pd.get_dummies(processed_df, columns=[
                                  'session_day_of_week', 'session_day_part'], prefix=['day', 'part'])

    return processed_df
