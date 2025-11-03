import openai
import os
from pydub import AudioSegment
from textblob import TextBlob
from collections import Counter
import nltk
nltk.download('punkt')

# Set up OpenAI API key
openai.api_key = 'your-openai-api-key'

# Function to convert audio file to WAV format (Whisper supports WAV format best)
def convert_audio_to_wav(input_audio_path, output_audio_path):
    audio = AudioSegment.from_file(input_audio_path)
    audio = audio.set_channels(1)  # Mono audio
    audio = audio.set_frame_rate(16000)  # Whisper supports 16kHz
    audio.export(output_audio_path, format="wav")

# Function to transcribe audio using Whisper API
def transcribe_audio_with_whisper(audio_path):
    # Open the audio file
    with open(audio_path, 'rb') as audio_file:
        response = openai.Audio.transcribe(
            model="whisper-1",  # You can choose other models if needed
            file=audio_file,
            language="en"
        )
    return response['text']

# Function to perform basic text analytics: Sentiment Analysis and Word Frequency
def analyze_text(text):
    # Sentiment analysis using TextBlob
    blob = TextBlob(text)
    sentiment = blob.sentiment  # This returns a tuple (polarity, subjectivity)
    polarity = sentiment.polarity
    subjectivity = sentiment.subjectivity

    # Word Frequency using NLTK and Counter
    words = nltk.word_tokenize(text.lower())  # Tokenize text and convert to lowercase
    word_counts = Counter(words)
    # Remove common stopwords (optional for clearer insights)
    stopwords = nltk.corpus.stopwords.words('english')
    filtered_word_counts = {word: count for word, count in word_counts.items() if word not in stopwords and len(word) > 2}

    return {
        'sentiment_polarity': polarity,
        'sentiment_subjectivity': subjectivity,
        'word_frequency': filtered_word_counts
    }

# Main function to integrate everything
def main(audio_file_path):
    # Convert the input audio to WAV format (if necessary)
    wav_audio_path = "audio_transformed.wav"
    convert_audio_to_wav(audio_file_path, wav_audio_path)

    # Transcribe the audio using Whisper API
    print("Transcribing audio...")
    transcription = transcribe_audio_with_whisper(wav_audio_path)
    print("Transcription complete.\n")
    print("Transcribed Text:\n", transcription)

    # Analyze the transcribed text
    print("\nAnalyzing Text...")
    analysis_results = analyze_text(transcription)
    
    # Output insights
    print("\nSentiment Analysis Results:")
    print(f"Polarity: {analysis_results['sentiment_polarity']}")
    print(f"Subjectivity: {analysis_results['sentiment_subjectivity']}")
    
    print("\nWord Frequency (Top 10 Words):")
    for word, count in analysis_results['word_frequency'].most_common(10):
        print(f"{word}: {count}")

if __name__ == '__main__':
    audio_file_path = 'path_to_your_audio_file.mp3'  # Path to your input audio file
    main(audio_file_path)

