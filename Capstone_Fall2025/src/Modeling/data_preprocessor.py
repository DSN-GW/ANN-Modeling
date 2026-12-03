"""Master preprocessing, reused by all six models.

Keep FSR and label for splitting, even when other features are missing.
Any derived text features are computed once and cached.
"""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from .model_config import MASTER_FILE, PREPROCESSED_FILE, TARGET, FSR_COLUMN, FEATURE_SETS, NLP_FEATURES


class NLPFeatureExtractor:
    def __init__(self):
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        import nltk
        try:
            self.stop_words = set(stopwords.words('english'))
        except LookupError:
            nltk.download('stopwords', quiet=True)
            self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()

        self.positive_words = {
            'like', 'likes', 'love', 'loves', 'enjoy', 'enjoys', 'good', 'great',
            'awesome', 'amazing', 'wonderful', 'fantastic', 'excellent', 'perfect',
            'happy', 'fun', 'cool', 'nice', 'best', 'favorite', 'prefer', 'prefers'
        }
        self.negative_words = {
            'dislike', 'dislikes', 'hate', 'hates', 'bad', 'terrible', 'awful',
            'horrible', 'worst', 'not', 'never', 'no', 'dont', "don't", 'doesnt',
            "doesn't", 'cannot', "can't", 'wont', "won't"
        }

    def extract_nlp_features(self, text):
        if pd.isna(text) or text == "":
            return self.get_empty_nlp_features()

        try:
            text = str(text).lower()
            from nltk.tokenize import word_tokenize, sent_tokenize
            from textblob import TextBlob
            import textstat
            import nltk
            try:
                words = word_tokenize(text)
                sentences = sent_tokenize(text)
            except LookupError:
                nltk.download('punkt', quiet=True)
                nltk.download('punkt_tab', quiet=True)
                words = word_tokenize(text)
                sentences = sent_tokenize(text)

            features = {}

            features['word_count'] = len(words)
            features['sentence_count'] = len(sentences)
            features['char_count'] = len(text)
            features['avg_word_length'] = np.mean([len(word) for word in words]) if words else 0
            features['avg_sentence_length'] = len(words) / len(sentences) if sentences else 0

            features['shortness_score'] = 1 / (1 + features['word_count'])

            unique_words = set(words)
            features['lexical_diversity'] = len(unique_words) / len(words) if words else 0

            blob = TextBlob(text)
            features['sentiment_polarity'] = blob.sentiment.polarity
            features['sentiment_subjectivity'] = blob.sentiment.subjectivity

            positive_count = sum(1 for word in words if word in self.positive_words)
            negative_count = sum(1 for word in words if word in self.negative_words)

            features['positive_word_count'] = positive_count
            features['negative_word_count'] = negative_count
            features['positive_word_ratio'] = positive_count / len(words) if words else 0
            features['negative_word_ratio'] = negative_count / len(words) if words else 0

            try:
                features['flesch_reading_ease'] = textstat.flesch_reading_ease(text)
                features['flesch_kincaid_grade'] = textstat.flesch_kincaid_grade(text)
            except:
                features['flesch_reading_ease'] = 0
                features['flesch_kincaid_grade'] = 0

            return features

        except Exception as e:
            return self.get_empty_nlp_features()

    def get_empty_nlp_features(self):
        return {
            'word_count': 0, 'sentence_count': 0, 'char_count': 0,
            'avg_word_length': 0, 'avg_sentence_length': 0, 'shortness_score': 1,
            'lexical_diversity': 0, 'sentiment_polarity': 0, 'sentiment_subjectivity': 0,
            'positive_word_count': 0, 'negative_word_count': 0,
            'positive_word_ratio': 0, 'negative_word_ratio': 0,
            'flesch_reading_ease': 0, 'flesch_kincaid_grade': 0
        }



def process_features(df: pd.DataFrame, include_nlp=True):
    """Compute NLP features when text exists; preserve other columns and FSR."""
    result = df.copy()
    text_col = "free_response_TDprof_norm"
    if include_nlp and text_col in result:
        # Avoid extracting again when the master table is already processed.
        if "word_count" not in result.columns:
            extractor = NLPFeatureExtractor()
            extracted = result[text_col].apply(extractor.extract_nlp_features)
            features = pd.DataFrame(extracted.to_list(), index=result.index)
            result = pd.concat([result, features], axis=1)
    return result


def load_master_data(force_recompute=False, include_nlp=True):
    if PREPROCESSED_FILE.exists() and not force_recompute:
        df = pd.read_csv(PREPROCESSED_FILE)
        requested = set().union(*map(set, FEATURE_SETS.values()))
        if include_nlp and requested.intersection(NLP_FEATURES) and not set(NLP_FEATURES).issubset(df.columns):
            # Upgrade a cached master that predates NLP feature extraction.
            df = process_features(df, include_nlp=True)
            df.to_csv(PREPROCESSED_FILE, index=False)
    else:
        if not MASTER_FILE.exists():
            raise FileNotFoundError(f"Master data missing: {MASTER_FILE}")
        df = pd.read_csv(MASTER_FILE)
        needed = {TARGET, FSR_COLUMN}
        if not needed.issubset(df.columns):
            raise ValueError(f"Master data missing required columns: {needed - set(df.columns)}")
        # Do not drop rows for missing feature values here; keep split population fixed.
        df = df.dropna(subset=[TARGET, FSR_COLUMN]).copy()
        df = process_features(df, include_nlp=include_nlp)
        PREPROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(PREPROCESSED_FILE, index=False)
    return df


def preprocess_training_data():
    """Compatibility wrapper: return the master processed dataframe, not a split."""
    return load_master_data(force_recompute=True)


def preprocess_prediction_data(df, is_test_data=False):
    """Transform new input data; is_test_data kept for older caller compatibility."""
    return process_features(df)


if __name__ == "__main__":
    print(load_master_data(force_recompute=True).shape)
