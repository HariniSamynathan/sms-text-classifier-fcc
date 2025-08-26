# Cell 1: Import libraries
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, GlobalAveragePooling1D, LSTM
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Cell 2: Load dataset
# Assuming dataset is already loaded as train_data and test_data
# If running locally, uncomment the lines below:
# train_data = pd.read_csv('train.csv')  # columns: 'label', 'message'
# test_data = pd.read_csv('test.csv')    # columns: 'label', 'message'

# Convert labels to numeric
train_data['label_num'] = train_data['label'].map({'ham':0, 'spam':1})
test_data['label_num'] = test_data['label'].map({'ham':0, 'spam':1})

# Cell 3: Tokenization
VOCAB_SIZE = 1000
MAX_LEN = 100
tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token='<OOV>')
tokenizer.fit_on_texts(train_data['message'])

train_sequences = tokenizer.texts_to_sequences(train_data['message'])
train_padded = pad_sequences(train_sequences, maxlen=MAX_LEN, padding='post', truncating='post')

test_sequences = tokenizer.texts_to_sequences(test_data['message'])
test_padded = pad_sequences(test_sequences, maxlen=MAX_LEN, padding='post', truncating='post')

# Labels
y_train = train_data['label_num'].values
y_test = test_data['label_num'].values

# Cell 4: Build model
model = Sequential([
    Embedding(VOCAB_SIZE, 16, input_length=MAX_LEN),
    GlobalAveragePooling1D(),
    Dense(24, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# Cell 5: Train model
history = model.fit(
    train_padded, y_train,
    epochs=10,
    validation_data=(test_padded, y_test),
    batch_size=32
)

# Cell 6: Prediction function
def predict_message(message):
    seq = tokenizer.texts_to_sequences([message])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding='post', truncating='post')
    probability = float(model.predict(padded)[0][0])
    label = 'spam' if probability >= 0.5 else 'ham'
    return [probability, label]

# Cell 7: Test function
example = "Congratulations! You've won a $1000 gift card. Call now!"
print(predict_message(example))

example2 = "Hey, are we still meeting for lunch today?"
print(predict_message(example2))
