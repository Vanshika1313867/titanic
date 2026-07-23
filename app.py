import joblib
import gradio as gr

# =====================================================
# Load Model
# =====================================================
model = joblib.load("titanic.pkl")

# =====================================================
# Prediction Function
# =====================================================
def predict(age, pclass, fare):
    try:
        prediction = model.predict([[age, pclass, fare]])[0]

        if prediction == 1:
            return "✅ Prediction: Survived"
        else:
            return "❌ Prediction: Did Not Survive"

    except Exception as e:
        return f"Error: {e}"


# =====================================================
# Gradio Interface
# =====================================================
interface = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="Age"),
        gr.Number(label="Passenger Class (1,2,3)"),
        gr.Number(label="Fare"),
    ],
    outputs=gr.Textbox(label="Prediction"),
    title="Titanic Survival Prediction",
    description="Enter passenger details to predict survival."
)

# =====================================================
# Launch
# =====================================================
if __name__ == "__main__":
    interface.launch(server_name="0.0.0.0", server_port=7860)
