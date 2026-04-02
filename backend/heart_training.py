import os
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Create a new folder where we will save our trained model
if not os.path.exists('models'):
    os.makedirs('models')

# Create a dataframe with the training data
df = pd.read_csv('./hd_training_dataset.csv')

# Display basic information about the dataset
print("Dataset Information:")
print(df.info())
print(f"\nHeart Cases: {df['heart_disease'].sum()}")

# Split the dataset into features and target variable
features_cols = ['age', 'weight', 'blooddSugar', 'bloodPressure', 'smoker', 'chronic_disease', 'diabetic', 'alcoholic']
X = df[features_cols].values    # Values of features - Independent variables
Y = df['heart_disease'].values   # Values of target variable

print("Before split")

# Split the dataset into training and testing sets
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42, stratify=Y)

print("After split")

# Print the shapes of the training and testing sets
# print(f"\nTraining set shape: {X_train.shape}, {y_train.shape}")
# print(f"\nTesting(validation) set shape: {X_test.shape}, {y_test.shape}")


# Train the model
model = LogisticRegression(max_iter=1001, random_state=42)
model.fit(X_train, Y_train)

# Make predictions on the test set
y_prediction = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# Calculate the other Metrics if needed
accuracy = accuracy_score(Y_test, y_prediction)
precision = precision_score(Y_test, y_prediction)
sensitivity = recall_score(Y_test, y_prediction)
cm = confusion_matrix(Y_test, y_prediction)
tn, fp, fn, tp = cm.ravel()
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
roc_auc_score = roc_auc_score(Y_test, y_pred_proba)

# Print the evaluation metrics
print(f"Accuracy: {accuracy:.2f}")
print(f"Precision: {precision:.2f}")
print(f"Sensitivity: {sensitivity:.2f}")
print(f"Specificity: {specificity:.2f}")
print(f"ROC AUC Score: {roc_auc_score:.2f}")    

# Create and save confusion matrix plot
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['No Heart Disease', 'Heart Disease'], yticklabels=['No Heart Disease', 'Heart Disease'])

plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.savefig('./models/confusion_matrix.png')
plt.close()

# Create anbd save ROC curve plot
from sklearn.metrics import roc_curve
fpr, tpr, thresholds = roc_curve(Y_test, y_pred_proba)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='blue', label='ROC curve (area = {:.2f})'.format(roc_auc_score))
plt.plot([0, 1], [0, 1], color='red', linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc='lower right')
plt.savefig('./models/roc_curve.png')
plt.close()


#Feature importance plot
feature_importance = pd.DataFrame({
    'Feature': features_cols, 'Importance': model.coef_[0]}).sort_values('Importance', ascending=False)
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importance, palette='viridis')
plt.title('Feature Importance') 
plt.savefig('./models/feature_importance.png')
plt.close()

# Save all results to a text file
with open('./models/model_results.txt', 'w') as f:
    f.write(f"Accuracy: {accuracy:.2f}\n")
    f.write(f"Precision: {precision:.2f}\n")
    f.write(f"Sensitivity: {sensitivity:.2f}\n")
    f.write(f"Specificity: {specificity:.2f}\n")
    f.write(f"ROC AUC Score: {roc_auc_score:.2f}\n")
    f.write(f"Confusion Matrix:\n")
    f.write(str(cm))
    f.write(f"Feature Importance:\n")
    f.write(feature_importance.to_string(index=False))

#Save the trained model using joblib

model_filename = './models/heart_disease_model.pkl'
joblib.dump(model, model_filename)

# Save features for later use in prediction
pd.Series(features_cols).to_csv('./models/features.csv', index=False, header=['Feature'])

print(f"\nmodel saved to {model_filename}")
print("Training complete and all results saved in the 'models' folder.")
print(f"\Target Accuracy: {accuracy:.2f} - Model trained and saved successfully!")