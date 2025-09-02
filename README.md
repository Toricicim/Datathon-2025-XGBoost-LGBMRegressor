# E-commerce Session Value Prediction Project

This project contains a machine learning model that aims to predict the final value (`session_value`) of a user session on an e-commerce platform. The project was developed using data from the Datathon 2025 Kaggle competition.

## Project Goal

The primary objective of this project is to build a regression model that predicts the financial value of a user session by analyzing behavioral events such as `VIEW`, `ADD_CART`, and `BUY` that occur during that session. Such a model can be used to measure the effectiveness of marketing campaigns, identify high-value sessions in real-time, and better understand user behavior.

## Methodology and Steps

The project was structured following an end-to-end data science workflow:

1.  **Data Analysis and Feature Engineering:**

    - The `event_time` column was converted to a `datetime` object to enable time-based analysis.
    - Time-based features such as `event_hour` and `day_of_week` were derived for each event.
    - The event-level dataset was **aggregated** to represent each `user_session` as a single row. During this process, new features were created, such as:
        - The total count of `VIEW`, `ADD_CART`, `BUY`, and `REMOVE_CART` events in each session.
        - The total duration of each session (`session_duration_minutes`).
        - The number of distinct products viewed in the session (`distinct_products_viewed`).
        - The starting hour of the session and the corresponding part of the day (`Morning`, `Afternoon`, etc.).
    - Extreme outliers in the `session_duration_minutes` feature were handled by clipping them at the 98th percentile of the data.
    - Categorical features created (`session_day_of_week`, `session_day_part`) were converted to a numerical format using One-Hot Encoding (`pd.get_dummies`).

2.  **Model Development and Selection:**
    - Due to its high performance on tabular data, a **LightGBM** model was established as the baseline, achieving an **RMSE score of 19.06**.
    - As an alternative, **XGBoost**, one of the most powerful models in the industry, was tested and observed to perform better with an **RMSE score of 18.78**.
    - A **hyperparameter optimization** attempt was made using `RandomizedSearchCV` to further improve the XGBoost model's performance. However, it was determined that the parameters found by this search did not yield better results than the model's default settings. Therefore, the project proceeded with the default XGBoost model.

## Results

After comparing the models, the **XGBoost Regressor** was selected as the best model for the project. The model achieved a **Root Mean Squared Error (RMSE) of 18.78** on the validation set. This result indicates that the model can predict the value of a session with an average error of approximately 18.78 units. It is believed that the features derived from session duration, event counts, and time-based attributes played a significant role in the model's success.

## Libraries and Tools Used

-   Python
-   Pandas & NumPy
-   Scikit-learn (`train_test_split`, `RandomizedSearchCV`, `metrics`)
-   **XGBoost & LightGBM**
-   VS Code & Jupyter Notebook
-   Kaggle API

## How to Run the Project

1.  **Clone the Repository:** Download this repository to your local machine using the `git clone` command.
2.  **Install Libraries:** Install the necessary libraries using the `requirements.txt` file:
    ```bash
    pip install -r requirements.txt
    ```
3.  **Download the Data:** Ensure your Kaggle API key (`kaggle.json`) is set up. Then, download the competition data into the `data/` folder using the following command in your terminal:
    ```bash
    kaggle competitions download -c datathon-2025 -p data/ --unzip
    ```
4.  **Train the Model:** Run the main script in the `src` folder to start the entire process of data preparation, model training, and prediction. Once complete, a `submission_final.csv` file will be created in the project's root directory.
    ```bash
    python src/train.py
    ```
