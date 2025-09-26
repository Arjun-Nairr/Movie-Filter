!pip install pandas scikit-learn sentence-transformers ipywidgets


import pandas as pd
import sklearn
from sentence_transformers import SentenceTransformer
import ipywidgets as widgets
from ipywidgets import interact
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np



!pip install pandas scikit-learn sentence-transformers ipywidgets


url = "https://raw.githubusercontent.com/sidooms/MovieTweetings/master/latest/movies.dat"


movies = pd.read_csv(url, sep="::", engine="python", names=["movieId", "title", "genres"])


model=SentenceTransformer('all-MiniLM-L6-v2')

movies['description'] = movies['description'].fillna('').astype(str)


movie_embeddings = model.encode(movies['description'].tolist(), show_progress_bar=True)



def recommend(query,top_k=5):
  query_embedding=model.encode([query])

  similarities=cosine_similarity(query_embedding,movie_embeddings)[0]

  top_idx=np.argsort(similarities)[::-1][:top_k]


  return movies.iloc[top_idx][['title','genres']]



def search(query):
  global top
  result=recommend(query,top_k=top)
  display(result)

top=int(input("enter number of entries you would like between 1-10: "))
if top_k in range(1,11):
  interact(search,query="")
else:
  print("select a number in range please")
