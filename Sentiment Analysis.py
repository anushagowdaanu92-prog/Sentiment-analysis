import pandas as pd
from textblob import TextBlob
import matplotlib.pyplot as plt

data = pd.read_csv(r'C:/Users/LENOVO/Documents/task4.csv')  
data['polarity'] = data['review'].apply(lambda x: TextBlob(x).sentiment.polarity)

def get_sentiment(score):
    if score > 0:
        return 'Positive'
    elif score < 0:
        return 'Negative'
    else:
        return 'Neutral'

data['Sentiment'] = data['polarity'].apply(get_sentiment)


sentiment_count = data['Sentiment'].value_counts()


plt.figure(figsize=(6,4))
sentiment_count.plot(kind='bar', color=['green','red','blue'])
plt.title('Sentiment Analysis Results')
plt.xlabel('Sentiment')
plt.ylabel('Count')
plt.show()