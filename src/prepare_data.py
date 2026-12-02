"""Общее разбиение Banknote Authentication для всех моделей ЛР6."""

from sklearn.model_selection import train_test_split


def split_banknote_data(data):
    """Убрать полные дубли и вернуть X_train, X_test, y_train, y_test."""
    unique_data = data.drop_duplicates()
    X = unique_data.drop(columns="class")
    y = unique_data["class"]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=67)
