import os
from music21 import stream, note, chord

# Create folders
for folder in ['data', 'model', 'output']:
    if not os.path.exists(folder):
        os.makedirs(folder)

# Create a sample MIDI file so the code doesn't crash on first run
def create_sample_midi():
    s = stream.Stream()
    melody = ['C4', 'E4', 'G4', 'C5', 'G4', 'E4', 'C4']
    for n in melody:
        s.append(note.Note(n))
    s.write('midi', fp='data/sample.mid')
    print("Created data/sample.mid for initial testing.")

if __name__ == "__main__":
    create_sample_midi()
