import glob
import pickle
import numpy as np
from music21 import converter, instrument, note, chord

def get_notes(midi_folder="data/*.mid"):
    """ Get all the notes and chords from the midi files in the folder """
    notes = []

    print(f"--- Parsing MIDI files in {midi_folder} ---")
    for file in glob.glob(midi_folder):
        midi = converter.parse(file)
        print(f"Parsing {file}")

        notes_to_parse = None

        try: # file has instrument parts
            s2 = instrument.partitionByInstrument(midi)
            notes_to_parse = s2.parts[0].recurse() 
        except: # file has notes in a flat structure
            notes_to_parse = midi.flat.notes

        for element in notes_to_parse:
            if isinstance(element, note.Note):
                notes.append(str(element.pitch))
            elif isinstance(element, chord.Chord):
                notes.append('.'.join(str(n) for n in element.normalOrder))

    with open('model/notes', 'wb') as filepath:
        pickle.dump(notes, filepath)

    return notes

def prepare_sequences(notes, n_vocab, sequence_length=50):
    """ Prepare the sequences used by the Neural Network """
    # Map notes to integers
    pitchnames = sorted(list(set(notes)))
    note_to_int = dict((note, number) for number, note in enumerate(pitchnames))

    network_input = []
    network_output = []

    # Create input sequences and the corresponding outputs
    for i in range(0, len(notes) - sequence_length, 1):
        sequence_in = notes[i:i + sequence_length]
        sequence_out = notes[i + sequence_length]
        network_input.append([note_to_int[char] for char in sequence_in])
        network_output.append(note_to_int[sequence_out])

    n_patterns = len(network_input)

    # Reshape the input into a format compatible with LSTM layers
    network_input = np.reshape(network_input, (n_patterns, sequence_length, 1))
    # Normalize input
    network_input = network_input / float(n_vocab)

    return (network_input, network_output)

if __name__ == "__main__":
    import os
    if not os.path.exists('model'): os.makedirs('model')
    notes = get_notes()
    print(f"Total notes processed: {len(notes)}")
