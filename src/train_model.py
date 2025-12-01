import mlflow
import mlflow.xgboost
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score
import data_loader

def train():
    mlflow.set_experiment('TELCO_CHURN_PREDICTION')

    with mlflow.start_run():
        print('Loading Data')
        raw_df = data_loader.load_and_clean_data()
        x, y = data_loader.prepare_features(raw_df)

        print("\n--- SANITY CHECK ---")
        print(f"Shape of X (Features): {x.shape}")
        print(f"Shape of y (Target):   {y.shape}")
        print(f"First 5 values of y:\n{y.head()}")
        print(y.dtype)
        print("--------------------\n")

        y = y.astype(int)  

        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

        print(y_train.shape)
        print(y_train.head())
        print(y_train.unique())
        print(y_train.value_counts())

        params = {
            "n_estimators": 100,
            "max_depth": 3,
            "learning_rate": 0.1,
            "eval_metric": 'logloss',
            "use_label_encoder": False
        }

        mlflow.log_params(params)

        model = xgb.XGBClassifier(**params)
        print('Training XGBoost...')
        model.fit(x_train, y_train)

        pred = model.predict(x_test)
        acc = accuracy_score(y_test, pred)
        rec = recall_score(y_test, pred)

        print(f"Accuracy: {acc:4f}")
        print(f"Recall: {rec:4f}")

        mlflow.xgboost.log_model(model, "churn_xgb_model")

        print("Model saved to MLFlow")

        model.save_model("final_model.json")
        print("Standalone model saved as 'final_model.json'")



if __name__ == "__main__":
    train()
