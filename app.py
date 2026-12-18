
import streamlit as st
import pickle
import requests


def fetch_poster(movie_id):

    api_key = st.secrets["TMDB_API_KEY"]

    url = (
        f"https://api.themoviedb.org/3/movie/"
        f"{movie_id}?api_key={api_key}"
    )

    response = requests.get(url, timeout=10)

    data = response.json()

    poster_path = data.get('poster_path')

    if poster_path:

        return (
            "https://image.tmdb.org/t/p/w500"
            + poster_path
        )

    return None


movies = pickle.load(
    open('models/movies.pkl', 'rb')
)

model = pickle.load(
    open('models/model.pkl', 'rb')
)

cv = pickle.load(
    open('models/vectorizer.pkl', 'rb')
)


def recommend(movie):

    # Get the positional index of the selected movie
    movie_index = movies[
        movies['title'] == movie
    ].index[0]

    # Convert movie tags into numerical vectors
    movie_vector = cv.transform(
        [movies.iloc[movie_index]['tags']]
    )

    # Find nearest movies
    distances, indices = model.kneighbors(
        movie_vector,
        n_neighbors=6
    )

    names = []
    ids = []

    for i in indices[0]:

        # Skip the selected movie
        if i == movie_index:
            continue

        names.append(
            movies.iloc[i]['title']
        )

        ids.append(
            movies.iloc[i]['id']
        )

    return names, ids


st.title('Movie Recommender System')
selected_movie = st.selectbox(
    'Select a movie',
    movies['title'].values
)

if st.button('Recommend'):

    names, ids = recommend(selected_movie)

    cols = st.columns(5)

    for col, name, movie_id in zip(
        cols, names, ids
    ):

        with col:

            st.write(name)

            poster = fetch_poster(movie_id)

            if poster:
                st.image(poster)




