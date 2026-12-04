"""Entry point: trains the model, saves artifacts and runs a sample prediction."""
from src.data import load_data
from src.model import train_model


def main():
    print("Cancer classification application started.")
    model, metrics = train_model(save=True)
    print(f"Model Accuracy: {metrics['accuracy']:.4f}")
    print(f"Malignant Recall: {metrics['recall_malignant']:.4f}")

    X, _, _, target_names = load_data()
    pred = model.predict(X[:1])[0]
    print(f"Sample prediction (first record): {target_names[pred]}")
    print("Artifacts saved to ./artifacts")


if __name__ == "__main__":
    main()
