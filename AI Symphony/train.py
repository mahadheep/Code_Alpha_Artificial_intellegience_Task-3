import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, LSTM, Activation, BatchNormalization as BatchNorm
from tensorflow.keras.utils import to_categorical
from preprocessing import prepare_sequences, get_notes
import os

def create_network(network_input, n_vocab):
    """ Create the structure of the neural network """
    model = Sequential()
    model.add(LSTM(
        512,
        input_shape=(network_input.shape[1], network_input.shape[2]),
        recurrent_dropout=0.3,
        return_sequences=True
    ))
    model.add(LSTM(512, return_sequences=True, recurrent_dropout=0.3,))
    model.add(LSTM(512))
    model.add(BatchNorm())
    model.add(Dropout(0.3))
    model.add(Dense(256))
    model.add(Activation('relu'))
    model.add(BatchNorm())
    model.add(Dropout(0.3))
    model.add(Dense(n_vocab))
    model.add(Activation('softmax'))
    
    model.compile(loss='categorical_crossentropy', optimizer='rmsprop')

    return model

def train_network():
    """ Train a Neural Network to generate music """
    notes = get_notes()

    # Get amount of pitch names
    n_vocab = len(set(notes))

    network_input, network_output = prepare_sequences(notes, n_vocab)

    # Convert output to categorical (One-hot encoding)
    network_output = to_categorical(network_output)

    model = create_network(network_input, n_vocab)

    print("--- Starting Training ---")
    # In a real project, increase epochs to 100+
    model.fit(network_input, network_output, epochs=10, batch_size=64)

    model.save('model/music_model.h5')
    print("Model saved to model/music_model.h5")

if __name__ == "__main__":
    train_network()
