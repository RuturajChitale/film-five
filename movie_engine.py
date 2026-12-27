"""Search and rank movies using only local files. No API or executable model files."""
from pathlib import Path
from difflib import get_close_matches
import re, unicodedata, zipfile, io, json
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

FIELDS = ['imdb_id','movie_name','release_year','description','genres','runtime_minutes',
          'imdb_rating','imdb_votes','keywords','director_ids']

def key(text):
    # Normalize accents and punctuation for search while preserving original display text.
    text = unicodedata.normalize('NFKD', str(text).casefold())
    text = ''.join(c for c in text if not unicodedata.combining(c))
    return ' '.join(re.findall(r'[^\W_]+', text, flags=re.UNICODE))

def parts(s):
    return sorted({x.strip().lower() for x in str(s).split(',') if x.strip()})

def tag_vectors(series, use_idf):
    if not series.str.strip().ne('').any():
        return sparse.csr_matrix((len(series),1),dtype=np.float32)
    model = TfidfVectorizer(analyzer=parts, lowercase=False, use_idf=use_idf,
                            binary=True, dtype=np.float32)
    return model.fit_transform(series).tocsr()

def save_index(path, frame, vectors=None):
    """Use ordinary JSON and bounded numeric arrays, with no pickle dependency."""
    if vectors is not None and vectors.shape != (len(frame),384):
        raise ValueError('Each movie needs one 384-element embedding.')
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        z.writestr('films.jsonl',frame[FIELDS].to_json(orient='records', lines=True, force_ascii=False))
        if vectors is not None:
            z.writestr('semantic.f16', np.asarray(vectors,dtype='<f2').tobytes())
        z.writestr('credits.txt','Information courtesy of IMDb (https://www.imdb.com). Used with permission.\n'
                   'Overviews and keywords from TMDB via Asaniczka on Kaggle. Individual personal use only.\n'
                   'This product uses the TMDB API but is not endorsed or certified by TMDB.')

def load_index(source,language_path=None):
    with zipfile.ZipFile(source) as z:
        if 'films.jsonl' not in z.namelist():
            raise ValueError('Choose movie_index.zip from step 16, not the original Movie_Catalog.zip.')
        if z.getinfo('films.jsonl').file_size > 150_000_000:
            raise ValueError('This index exceeds the memory budget for this app.')
        df = pd.read_json(io.BytesIO(z.read('films.jsonl')), orient='records',lines=True,
                          convert_dates=False, dtype={'imdb_id':str,'movie_name':str})
        if len(df)>150000 or len(df)<6 or not set(FIELDS).issubset(df.columns):
            raise ValueError('Unexpected index format or size. Rebuild with the notebook defaults.')
        vectors=None
        if 'semantic.f16' in z.namelist():
            if z.getinfo('semantic.f16').file_size != len(df)*384*2:
                raise ValueError('The vectors and movie table do not match.')
            vectors=np.frombuffer(z.read('semantic.f16'),dtype='<f2').reshape(len(df),384)
        compiled=None
        if 'terms.json' in z.namelist():
            compiled=(sparse.load_npz(io.BytesIO(z.read('words.npz'))),
                      np.asarray(json.loads(z.read('terms.json')),dtype=object))
            if compiled[0].shape!=(len(df),len(compiled[1])):
                raise ValueError("Search features do not match the film table.")
    if language_path and Path(language_path).exists():
        lookup=pd.read_csv(language_path,dtype=str).set_index('imdb_id').language
        df['language']=df.imdb_id.map(lookup).fillna('Unknown')
    return MovieIndex(df,vectors,compiled)

class MovieIndex:
    def __init__(self,frame,vectors=None,compiled=None):
        d = frame[FIELDS].reset_index(drop=True).copy()
        if not d.imdb_id.is_unique or len(d)<6:
            raise ValueError('Need at least six films and one unique IMDb ID per row.')
        for col in ['movie_name','description','genres','keywords','director_ids']:
            d[col]=d[col].fillna('').astype(str)
        d['language']=frame['language'].reset_index(drop=True).fillna('Unknown') if 'language' in frame else 'Unknown'
        self.runtime=pd.to_numeric(d.runtime_minutes,errors='coerce').to_numpy(dtype=float)
        self.lang=d.language.to_numpy()
        self.language_choices=sorted(set(self.lang))
        self.genre_choices=sorted({part.strip() for group in d.genres for part in group.split(',') if part.strip()})
        labels=[set(x.strip() for x in group.split(',')) for group in d.genres]
        self.genre_flags={g:np.array([g in row for row in labels]) for g in self.genre_choices}
        self.df=d
        self.directors=tag_vectors(d.director_ids,False)
        self.documentary=d.genres.str.contains('Documentary').to_numpy()
        self.names=[key(s) for s in d.movie_name]
        self.by_id={s:i for i,s in enumerate(d.imdb_id)}
        self.exact={}
        for i,s in enumerate(self.names):
            self.exact.setdefault(s,[]).append(i)
        if compiled is not None:
            self.text,self.tokens=compiled
        else:
            self.words=TfidfVectorizer(stop_words='english',strip_accents='unicode',
                ngram_range=(1,2),min_df=2 if len(d)>=100 else 1,max_features=90000,
                sublinear_tf=True,dtype=np.float32, norm='l2')
            self.text=self.words.fit_transform(d.description).tocsr()
            self.tokens=self.words.get_feature_names_out()
        self.tags=tag_vectors(d.keywords,True)
        self.genres=tag_vectors(d.genres,False)
        self.vectors=None
        if vectors is not None:
            v=np.asarray(vectors,dtype=np.float32)
            if v.shape!=(len(d),384) or not np.isfinite(v).all():
                raise ValueError('Bad embedding shape or values.')
            self.vectors=normalize(v)
        self.votes=d.imdb_votes.to_numpy(dtype=float)
        self.ratings=d.imdb_rating.to_numpy(dtype=float)
        self.years=d.release_year.to_numpy(dtype=int)
        # Shrink uncertain ratings toward the overall mean. This is a ranking prior only.
        prior=5000
        weighted=(self.votes*self.ratings + prior*self.ratings.mean())/(self.votes+prior)
        self.quality=np.clip((weighted-5)/3.5,0,1)

    def label(self,i):
        r=self.df.iloc[i]
        return f"{r.movie_name} ({int(r.release_year)}) · {r.imdb_id}"

    def search(self,title,limit=15):
        query=title.strip()
        if query in self.by_id:
            return [self.by_id[query]]
        year=None
        match=re.fullmatch(r'(.+?)\s+\(?(\d{4})\)?', query)
        if match and key(query) not in self.exact:
            query,year=match.group(1),int(match.group(2))
        q=key(query)
        if not q:
            return []
        found=self.exact.get(q,[])
        if not found:
            found=[i for i,n in enumerate(self.names) if n.startswith(q)]
            if len(found)<limit:
                found.extend(i for i,n in enumerate(self.names) if q in n and not n.startswith(q))
        if not found and len(q)>=3:
            near=get_close_matches(q,self.exact.keys(),n=6,cutoff=.67)
            found=[i for name in near for i in self.exact[name]]
        return [i for i in found if year is None or self.years[i]==year][:limit]

    def resolve(self,title,year=None):
        query=title.strip()
        if query in self.by_id:
            return self.by_id[query]
        ids=self.exact.get(key(query),[])
        if year is not None:
            ids=[i for i in ids if self.years[i]==int(year)]
        if len(ids)!=1:
            choices=ids or self.search(query,6)
            options=' | '.join(self.label(i) for i in choices[:6])
            raise ValueError('Select an exact title and year or an IMDb ID. '+(options or 'No match in this index.'))
        return ids[0]

    @staticmethod
    def cosine(X,i):
        # Each row is L2-normalized. The result is a single N-element vector.
        return (X @ X[i:i+1].T).toarray().ravel()

    def scores(self,i,baseline=False):
        word=self.cosine(self.text,i).clip(0,1)
        if baseline:
            return word
        # A rare keyword and an exact phrase give complementary evidence.
        # Renormalize the active components if a source field is absent.
        signals=[]
        if self.vectors is not None:
            signals.append((.51,(self.vectors @ self.vectors[i]).clip(0,1)))
        if self.text[i:i+1].nnz:
            signals.append((.15,np.sqrt(word)))
        if self.tags[i:i+1].nnz:
            signals.append((.17,np.sqrt(self.cosine(self.tags,i).clip(0,1))))
        if self.genres[i:i+1].nnz:
            signals.append((.10,self.cosine(self.genres,i).clip(0,1)))
        if not signals:
            raise ValueError('No features for this movie. Try another title.')
        content=sum(w*x for w,x in signals)/sum(w for w,x in signals)
        return content

    def explain(self,i,j):
        left,right=self.df.iloc[i],self.df.iloc[j]
        common=sorted(set(parts(left.keywords)) & set(parts(right.keywords)))
        genres=sorted(set(parts(left.genres)) & set(parts(right.genres)))
        shared=self.text[i:i+1].multiply(self.text[j:j+1]).tocsr()
        words=[str(self.tokens[shared.indices[t]]) for t in np.argsort(-shared.data)[:3]]
        info=[]
        if set(parts(left.director_ids)) & set(parts(right.director_ids)):
            info.append('Shared director')
        if common:
            info.append('Themes · '+', '.join(common[:4]))
        elif words:
            info.append('Plot terms · '+', '.join(words))
        if genres:
            info.append('Genres · '+', '.join(genres))
        return '   /   '.join(info) or 'Related plot language'

    def eligible(self, *, min_votes=0,min_rating=0,from_year=0,to_year=9999,
                 min_minutes=0,max_minutes=0,genres=(),genre_mode='Any',languages=(),exclude_ids=()):
        keep=(self.votes>=min_votes)&(self.ratings>=min_rating)
        keep &= (self.years>=from_year)&(self.years<=to_year)
        if min_minutes or max_minutes:
            keep &= (self.runtime>0)&(self.runtime>=min_minutes)
            if max_minutes:
                keep &= self.runtime<=max_minutes
        if genres:
            flags=[self.genre_flags[g] for g in genres]
            keep &= np.logical_and.reduce(flags) if genre_mode=='All' else np.logical_or.reduce(flags)
        if languages:
            keep &= np.isin(self.lang,languages)
        for iid in exclude_ids:
            if iid in self.by_id:
                keep[self.by_id[iid]]=False
        return keep

    def ordered(self,pool,sort_by,scores):
        if sort_by=='IMDb rating':
            return pool[np.lexsort((pool,-scores[pool],-self.votes[pool],-self.ratings[pool]))]
        if sort_by=='Most votes':
            return pool[np.lexsort((pool,-scores[pool],-self.ratings[pool],-self.votes[pool]))]
        return pool[np.lexsort((pool,-self.votes[pool],-scores[pool]))]

    def browse(self,k=5,sort_by='IMDb rating',**filters):
        pool=np.flatnonzero(self.eligible(**filters))
        return self.ordered(pool,sort_by,self.quality)[:k].tolist()

    def rank(self,i,k=5,*,baseline=False,diversify=True,sort_by='Similarity',**filters):
        if k<1:
            raise ValueError('k must be positive.')
        scores=self.scores(i,baseline)
        keep=self.eligible(**filters)
        keep[i]=False
        # Retrieve by content first. Quality only reranks plausible candidates.
        pool=np.flatnonzero(keep)
        if not baseline:
            shared=self.cosine(self.directors,i)
            scores=scores+.055*shared-.05*(self.documentary!=self.documentary[i])
        cap=max(100,k)
        if len(pool)>cap:
            pool=pool[np.argpartition(-scores[pool],cap-1)[:cap]]
        if not baseline:
            era=np.exp(-np.abs(self.years-self.years[i])/22)
            confidence=np.clip((np.log10(np.maximum(1,self.votes))-3)/3,0,1)
            scores=.76*scores+.125*self.quality+.075*confidence+.04*era
            scores-=.035*np.maximum(0,5.5-self.ratings)
        pool=self.ordered(pool,sort_by,scores)
        if sort_by!='Similarity':
            # Only sort neighbors that pass all filters. Keep the ranking monotonic.
            diversify=False
        selected=[]
        adjusted=scores[pool].copy() if sort_by=='Similarity' else -np.arange(len(pool),dtype=float)
        seen_plots={self.df.description.iat[i].strip().casefold()}
        seen_titles={(self.names[i],self.years[i])}
        while len(selected)<k and np.isfinite(adjusted).any():
            pos=int(np.argmax(adjusted))
            j=int(pool[pos])
            adjusted[pos]=-np.inf
            plot=self.df.description.iat[j].strip().casefold()
            name_year=(self.names[j],self.years[j])
            if plot in seen_plots or name_year in seen_titles:
                continue
            selected.append(j)
            seen_plots.add(plot)
            seen_titles.add(name_year)
            if diversify and not baseline:
                overlap=(self.text[pool] @ self.text[j:j+1].T).toarray().ravel()
                if self.vectors is not None:
                    overlap=.65*(self.vectors[pool] @ self.vectors[j])+.35*overlap
                # Small penalty only for highly redundant results, not a genre quota.
                adjusted-=.10*np.maximum(0,overlap-.48)
        return selected

    def recommend(self,title,year=None,**filters):
        i=self.resolve(title,year)
        ids=self.rank(i,**filters)
        result=self.df.iloc[ids].drop(columns=['keywords','director_ids']).copy()
        result['why']=[self.explain(i,j) for j in ids]
        result.index=pd.RangeIndex(1,len(result)+1,name='rank')
        return result
