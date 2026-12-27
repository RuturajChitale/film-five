"""Film Five. Run with python -m streamlit run app.py."""
from pathlib import Path
from html import escape
import io, zipfile
import pandas as pd
import streamlit as st
from movie_engine import load_index

st.set_page_config(page_title="Film Five",layout="wide",initial_sidebar_state="expanded")
BASE=Path(__file__).resolve().parent
PARTS=[BASE/f"film_{i:02d}.bin" for i in range(1,4)]
LANG=BASE/"languages.csv"

@st.cache_resource(show_spinner="Opening the film index…")
def load_library(paths,version):
    # Only the read-only film catalog is shared. Watched lists are session-local.
    payload=io.BytesIO()
    for path in paths:
        payload.write(path.read_bytes())
    payload.seek(0)
    return load_index(payload, LANG)

paths=[BASE/"movie_index.zip"] if (BASE/"movie_index.zip").exists() else PARTS
missing=[p.name for p in paths+[LANG] if not p.is_file()]
if missing:
    st.error("Missing files in the app folder: "+", ".join(missing)+". Upload all seven files together.")
    st.stop()
try:
    engine=load_library(paths,tuple(p.stat().st_mtime_ns for p in paths+[LANG]))
except (ValueError,KeyError,zipfile.BadZipFile,OSError,EOFError):
    st.error("Could not read the movie index. Replace all three film parts together from one build.")
    st.stop()

st.html("""
<style>
[data-testid="stMainBlockContainer"],.main .block-container {max-width:1040px;padding-top:3.5rem;padding-bottom:3rem;}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {padding-top:2.5rem;}
.ff-tag {font:700 .78rem/1.5 system-ui,sans-serif;letter-spacing:.19em;color:#167a69}
.ff-tag b {color:#cd602e;padding-right:.55em}
.ff-title {font:600 clamp(2.1rem,4.6vw,3.3rem)/1.12 Georgia,serif;letter-spacing:-.045em;margin:.2em 0 .12em}
.ff-rule {border-top:1px solid #899a9b50;margin-top:.6em}
.ff-card {display:grid;grid-template-columns:3.6em minmax(0,1fr);gap:.6em;padding-top:.35rem}
.ff-card .no {color:#c35426;font:italic 2rem Georgia,serif}
.ff-card .name {font:600 1.57rem/1.2 Georgia,serif;letter-spacing:-.015em}
.ff-card .yr {font:400 1rem system-ui,sans-serif;opacity:.7}
.ff-card .facts {font:600 .88rem/1.55 system-ui,sans-serif;color:#157565;margin:.47rem 0}
.ff-card .plot {font:400 1rem/1.53 system-ui,sans-serif}
.ff-card .reason {opacity:.75;font-size:.86rem;margin-top:.6rem}
@media(prefers-color-scheme:dark){.ff-tag,.ff-card .facts {color:#50a995}.ff-card .no {color:#ee885a}}
@media(max-width:575px){.ff-card {grid-template-columns:2rem minmax(0,1fr)}.ff-card .no {font-size:1.45rem}.ff-card .name {font-size:1.28rem}}
</style>
""")
state=st.session_state
state.setdefault("watched",set())
defaults=dict(rating=0.0,votes=0,start=int(engine.years.min()),end=int(engine.years.max()),
              shortest=0,longest=0,genres=[],languages=[],match="Any",hide=True)
def preset(popular=False):
    for k,v in defaults.items():
        state[k]=v
    if popular:
        state.update(rating=7.5,votes=700000,start=2001)

def toggle(iid):
    state.watched=state.watched.symmetric_difference({iid})

def import_seen():
    f=state.get("watched_file")
    if f:
        lines=f.getvalue().decode("utf-8-sig",errors="ignore").splitlines()
        good={line.split()[0] for line in lines if line.strip() and line.split()[0] in engine.by_id}
        state.watched=state.watched.union(good)
        state.notice=f"Recognized {len(good)} watched films."

def remove_all():
    state.watched=set()
    state.pop("notice",None)

for k,v in defaults.items():
    state.setdefault(k,v)
def short(i):
    return f"{engine.df.movie_name.iat[i]} ({engine.years[i]})"
def label(i):
    return f'{short(i)} · {engine.df.imdb_id.iat[i]}'

with st.sidebar:
    st.subheader("Result filters")
    st.caption("Changes apply immediately. Your input film stays available.")
    st.button("7.5+  ·  700k votes  ·  2001+",type="primary",on_click=preset,args=(True,),width="stretch")
    st.button("Reset filters",on_click=preset,width="stretch")
    st.slider("Minimum IMDb rating",0.0,10.0,step=0.1,key="rating")
    st.number_input("Minimum votes",min_value=0,step=1000,key="votes",
                    help="Type any whole number, such as 700000. Use 0 for no extra minimum.")
    first,last=st.columns(2)
    first.number_input("From year",min_value=1800,max_value=2100,key="start",step=1)
    last.number_input("To year",min_value=1800,max_value=2100,key="end",step=1)
    st.multiselect("Genres",engine.genre_choices,key="genres",placeholder="All genres")
    if len(state.genres)>1:
        st.radio("Match selected genres",["Any","All"],horizontal=True,key="match")
    st.multiselect("Original language",engine.language_choices,key="languages",
                   placeholder="All languages",help="Original film language. Dubs and subtitle tracks are not included.")
    with st.expander("Runtime in minutes",expanded=bool(state.shortest or state.longest)):
        left,right=st.columns(2)
        left.number_input("Minimum",min_value=0,step=1,key="shortest")
        right.number_input("Maximum",min_value=0,step=1,key="longest")
        st.caption("0 leaves that end open. A time limit hides films with unknown runtime.")
    st.checkbox("Exclude watched films",key="hide")
    with st.expander(f"Watched list  ·  {len(state.watched)}"):
        watched_query=st.text_input("Add a watched film",placeholder="Search for a title",max_chars=100)
        if watched_query.strip():
            options=[i for i in engine.search(watched_query,20) if engine.df.imdb_id.iat[i] not in state.watched]
            if options:
                w=st.selectbox("Choose a film to add",options,format_func=label)
                st.button("Add to watched",on_click=toggle,args=(engine.df.imdb_id.iat[w],))
            else:
                st.caption("No new matches. Check the spelling or your list.")
        if state.watched:
            saved=sorted(state.watched,key=lambda iid:short(engine.by_id[iid]))
            choice=st.selectbox("Saved films",saved,format_func=lambda iid:short(engine.by_id[iid]))
            st.button("Remove selected",on_click=toggle,args=(choice,))
            st.button("Clear list",on_click=remove_all)
            text="".join(iid+"  "+short(engine.by_id[iid])+"\n" for iid in saved)
            st.download_button("Save watched list",text,file_name="watched.txt",mime="text/plain")
        st.file_uploader("Restore watched list",type="txt",key="watched_file",on_change=import_seen)
        if "notice" in state:
            st.caption(state.notice)
        st.caption("The list lasts for this browser session. Save a copy to use next time.")

st.html('<div class="ff-tag"><b>◆</b> FILM FIVE</div><div class="ff-title">What should I watch?</div>')
st.caption(f"{len(engine.df):,} feature films  ·  Set your filters in the sidebar, or start with a film you like.")
mode=st.radio("Search mode",["Similar movies","Browse all movies"],horizontal=True,label_visibility="collapsed")
similar=mode=="Similar movies"
selected=None
if similar:
    a,b=st.columns([1,1.25])
    query=a.text_input("Movie title or IMDb ID",value="Heat",placeholder="Try Rush or Inception",max_chars=100)
    choices=engine.search(query,25)
    if choices:
        selected=b.selectbox("Choose the release",choices,format_func=label)
    else:
        b.info("Try a title or IMDb ID, or switch to Browse all movies.")
first,second=st.columns([1.25,1])
sorting=first.selectbox("Sort by",(["Similarity"] if similar else [])+["IMDb rating","Most votes"],
                        key="similar_sort" if similar else "browse_sort")
limit=second.selectbox("Number of results",[5,10,15,20],key="number")
if state.start>state.end or (state.longest and state.shortest>state.longest):
    st.warning("The minimum exceeds the maximum. Check your year and duration limits.")
    st.stop()
filters=dict(min_votes=state.votes,min_rating=state.rating,from_year=state.start,to_year=state.end,
             min_minutes=state.shortest,max_minutes=state.longest,genres=state.genres,
             genre_mode=state.get("match","Any"),languages=state.languages,
             exclude_ids=tuple(state.watched) if state.hide else ())
if similar and selected is None:
    st.stop()
if similar:
    ids=engine.rank(selected,k=limit,sort_by=sorting,**filters)
    heading="Like "+short(selected)
    if sorting!="Similarity":
        st.caption("Sorted within the closest 100 eligible matches. To sort the full catalog, choose Browse all movies.")
else:
    ids=engine.browse(k=limit,sort_by=sorting,**filters)
    heading="Top rated" if sorting=="IMDb rating" else "Most voted"
st.subheader(f"{heading}  ·  {len(ids)}")
if len(ids)<limit:
    st.info(f"Only {len(ids)} films qualify. Try a wider release range, fewer genres or a lower vote minimum.")
for number,j in enumerate(ids,1):
    r=engine.df.iloc[j]
    facts=[f"IMDb {r.imdb_rating:.1f}/10",f"{int(r.imdb_votes):,} votes",r.language]
    if pd.notna(r.runtime_minutes) and r.runtime_minutes>0:
        facts.append(f"{int(r.runtime_minutes)} min")
    if r.genres:
        facts.append(", ".join(x.strip() for x in r.genres.split(",")))
    why=escape(engine.explain(selected,j)) if similar else ""
    st.html(f"""<div class="ff-rule"></div><article class="ff-card">
    <div class="no">{number:02}</div><div><div class="name">{escape(r.movie_name)}
    <span class="yr">({int(r.release_year)})</span></div>
    <div class="facts">{escape('  ·  '.join(facts))}</div>
    <div class="plot">{escape(r.description)}</div>
    <div class="reason">{why}</div></div></article>""")
    watched=r.imdb_id in state.watched
    st.button("Remove from watched" if watched else "Mark as watched",
              key="seen_"+r.imdb_id,on_click=toggle,args=(r.imdb_id,))
st.divider()
st.caption("Information courtesy of IMDb (https://www.imdb.com). Used with permission.")
st.caption("Overviews, tags and original languages from TMDB via Asaniczka. Private, personal use.")
