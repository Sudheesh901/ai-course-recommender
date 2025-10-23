import streamlit as st
from src.recommend  import recommend_by_text, recommend_for_item

st.set_page_config(page_title="Article Recommender", layout="wide")

st.title("AI course recommendation engine")

st.write("write your query to get relevant course recommendations")

#input box for user query
query=st.text_area("Enter your query here", height=100)
top_k=st.slider("Number of recommendations to show", min_value=1, max_value=10,value=5)

if st.button("Get Recommendations"):
    if not query.strip():
        st.warning("please enter a valid query")
    else:
        with st.spinner("Generating recommendations..."):
            result=recommend_by_text(query,top_k=top_k)
        if not result:
            st.info("No recommendations found.")
        else:
            st.success(f"Found {len(result)} recommendations:")
            for i,r in enumerate(result, start=1):
                md =r["metadata"]
                st.markdown(f"**{i}. {md.get('title', 'N/A')}**")
                st.markdown(f"Category: {md.get('category', 'N/A')}")
                st.markdown(f"Score: {r['score']:.4f}")
                st.markdown(f"Description: {md.get('description', 'N/A')[:300]}...")
                st.markdown("---")