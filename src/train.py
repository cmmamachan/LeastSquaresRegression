import numpy as np
import mlflow
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.data import load_exam_data
from src.model import ExamModel, MODEL_PATH
def main():
    X, y = load_exam_data()
    mlflow.set_experiment("midterm final LSregression")
    with mlflow.start_run(run_name="LinearRegression Midterm Final"):
        exam_model = ExamModel.train(X, y)
        y_pred = exam_model.model.predict(X)

        mae = mean_absolute_error(y, y_pred) 
        mse = mean_squared_error(y, y_pred) 
        rmse = np.sqrt(mse) 
        r2 = r2_score(y, y_pred)

        print("\nModel Evaluation Metrics")
        print("------------------------")
        print(f"MAE : {mae:.3f}")
        print(f"MSE : {mse:.3f}")
        print(f"RMSE : {rmse:.3f}")
        print(f"R2 : {r2:.3f}")
        mlflow.log_param("model_type", "linear_regression")
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("mse", mse)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2", r2)

        exam_model.save(MODEL_PATH)
        mlflow.log_artifact(str(MODEL_PATH))

if __name__ == "__main__": 
    main()