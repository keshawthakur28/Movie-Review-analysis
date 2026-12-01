
import streamlit as st
import joblib

# --------------------------------
# 1. Load Saved Model and Vectorizer
# --------------------------------

try:
    vector = joblib.load("vector.pkl")
    model = joblib.load("knn_model.pkl")

except FileNotFoundError:
    st.error("Model files not found! Please check vector.pkl and knn_model.pkl.")
    st.stop()

# --------------------------------
# 2. Streamlit App Title
# --------------------------------

st.title("🎬 Movie Review Sentiment Analysis")

st.write("Enter your movie review below to check whether it is Positive or Negative.")

# --------------------------------
# 3. Take Review Input
# --------------------------------

review = st.text_area(
    "Enter your movie review:",
    placeholder="Write your movie review here..."
)

# --------------------------------
# 4. Prediction Button
# --------------------------------

if st.button("Predict Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a review.")

    else:

        try:
            # Convert review into TF-IDF
            review_vector = vector.transform([review])

            # Make Prediction
            prediction = model.predict(review_vector)[0]

            # Display Prediction Result
            st.subheader("Prediction Result")

            if prediction == 1:
                st.success("😊 Positive Review")

            else:
                st.error("😞 Negative Review")

        except Exception as e:
            st.error(f"Prediction Error: {e}")

# --------------------------------
# 5. Footer
# --------------------------------

st.markdown("---")
st.write("Built using Python, Streamlit, TF-IDF and KNN Model")
