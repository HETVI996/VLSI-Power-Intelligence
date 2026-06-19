from src.pipeline.train_pipeline import TrainPipeline
from src.components.data_transformation import TARGET_TOTAL_POWER, TARGET_LEAKAGE_POWER

print("=== Training Total Power model ===")
report1 = TrainPipeline(target_column=TARGET_TOTAL_POWER).run()
print(f"Best: {report1['best_model_name']}  R2: {report1['best_model_r2']}")

print()
print("=== Training Leakage Power model ===")
report2 = TrainPipeline(target_column=TARGET_LEAKAGE_POWER).run()
print(f"Best: {report2['best_model_name']}  R2: {report2['best_model_r2']}")