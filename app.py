import streamlit as st
import joblib
import numpy as np

# Title of the app
st.title("Machine Learning Prediction App")

# Load the trained model
@st.cache_resource
def load_model():
    model = joblib.load("ml_model.joblib")
    return model

model = load_model()

st.success("Model loaded successfully!")

# Sidebar for user input
st.sidebar.header("User Input Features")

# Example input fields (modify according to your dataset)
feature1 = st.sidebar.number_input("Enter Feature 1", value=0.0)
feature2 = st.sidebar.number_input("Enter Feature 2", value=0.0)
feature3 = st.sidebar.number_input("Enter Feature 3", value=0.0)

# Convert inputs into numpy array
input_data = np.array([[feature1, feature2, feature3]])

# Prediction button
if st.button("Predict"):
    prediction = model.predict(input_data)
    st.subheader("Prediction Result")
    st.write(prediction)

# Optional: Show model accuracy (manually set or load from file)
accuracy = 0.95  # Change this to your actual model accuracy

st.sidebar.markdown("---")
st.sidebar.subheader("Model Information")
st.sidebar.write(f"Model Accuracy: {accuracy * 100:.2f}%")

# Footer
st.markdown("---")
st.caption("Developed using Streamlit for Machine Learning Model Deployment")
