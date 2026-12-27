from pathlib import Path

import numpy as np
import streamlit as st

from notebooks.recommend import recommend

st.set_page_config(page_title='MovieLens | One film', page_icon='🎬')


@st.cache_resource
def load_model(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


st.caption('MOVIELENS 32M   /   ALTERNATING LEAST SQUARES')
st.title('What should I watch next?')
path = Path(__file__).with_name('movies.npz')
if not path.exists():
    st.info('Run recommendations.ipynb once to create movies.npz.')
    st.stop()

model = load_model(path)
choices = np.flatnonzero(model['count'] >= 100)
first = np.flatnonzero(model['ids'][choices] == 4993)[0]
choice = st.selectbox('Choose a film with at least 100 ratings', list(choices),
                      index=int(first), format_func=lambda j: model['titles'][j])
rating = st.slider('Your rating', 0.5, 5., 5., 0.5)

with st.expander('Ranking settings'):
    weight = st.slider('Movie bias weight', 0., 1., 0.05, 0.01)
    minimum = st.select_slider('Minimum ratings per candidate', [0, 20, 100, 500, 1000], 100)
    st.caption('A larger weight favours movies with higher average appeal.')

result = recommend(model, [model['ids'][choice]], [rating], weight, minimum)
result.index = np.arange(1, len(result) + 1)
st.subheader('Your top 10')
st.dataframe(result[['title', 'ratings', 'score']], width='stretch',
             column_config={'title': 'Film', 'ratings': 'Ratings',
                            'score': st.column_config.NumberColumn('Score', format='%.4f')})
st.caption('The score ranks films for this profile. It is independent of the star scale.')
