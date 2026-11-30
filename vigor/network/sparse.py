"""Sparse typed-graph helpers."""
from __future__ import annotations
import numpy as np,pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

_DUPLICATE_RULES=('min','max','mean','sum','first')


def edge_table_to_csr(edges,*,nodes=None,cost_col='cost',directed=False,duplicates='min'):
    """Construct aligned sparse adjacency from a table of weighted node edges.

    Each node pair is stored once. Undirected tables may list a pair in both
    directions or several times (e.g. one row per evidence type); those rows
    are combined with ``duplicates`` instead of being summed, so ``a->b`` plus
    ``b->a`` with cost 1 stays cost 1. Use ``'min'`` for costs/distances and
    ``'max'`` for weights/confidences. Rows naming nodes outside ``nodes`` are
    dropped. The returned matrix is symmetric for ``directed=False``.

    Parameters
    ----------
    edges : sequence or mapping or None
        Graph adjacency/path specification or edge-aligned values. Node pairs must match the
        graph's trait/gene identifiers; None imposes no optional constraint/annotation.

    nodes : sequence, index or scalar
        Axis/node identifiers or positions selected by the local lookup below. Values must refer
        to the supplied object and preserve the requested output ordering. Default: ``None``.
        None delegates to the local fallback shown in this body; it is not an additional
        numeric/category value. Passed to ``sparse.coo_matrix`` as ``shape``.

    cost_col : str
        Input for the operation ``float(getattr(x, cost_col, 1.0))``. See
        ``vigor.network.sparse.edge_table_to_csr`` and its caller for the scientific
        representation; the shown operation constrains the required type/shape. Default:
        ``'cost'``.

    directed : bool
        Context/control value read by the enclosing operation; its contract follows the explicit
        local use and the caller. Default: ``False``.

    Returns
    -------
    object
        Computed result from ``(A, nodes, idx)``; see the summary and the called implementation for its labeled/numerical representation.
    """
    if duplicates not in _DUPLICATE_RULES:
        raise ValueError(f'duplicates must be one of {_DUPLICATE_RULES}')
    d=pd.DataFrame(edges)
    if not {'source','target'}.issubset(d.columns):
        raise ValueError('edges need source and target columns')
    src=d['source'].astype(str).to_numpy();tgt=d['target'].astype(str).to_numpy()
    if nodes is None:nodes=sorted(set(src)|set(tgt))
    nodes=list(map(str,nodes));lookup=pd.Index(nodes)
    if not lookup.is_unique:raise ValueError('node identifiers must be unique')
    idx={n:i for i,n in enumerate(nodes)}
    a=lookup.get_indexer(src);b=lookup.get_indexer(tgt)
    w=(pd.to_numeric(d[cost_col],errors='coerce').to_numpy(float) if cost_col in d
       else np.ones(len(d)))
    keep=(a>=0)&(b>=0);a,b,w=a[keep],b[keep],w[keep]
    if not directed:a,b=np.minimum(a,b),np.maximum(a,b)
    if len(a):
        g=pd.DataFrame({'a':a,'b':b,'w':w}).groupby(['a','b'],sort=False).w.agg(duplicates)
        a=g.index.get_level_values(0).to_numpy();b=g.index.get_level_values(1).to_numpy()
        w=g.to_numpy(float)
    if not directed:
        off=a!=b;a,b,w=np.r_[a,b[off]],np.r_[b,a[off]],np.r_[w,w[off]]
    n=len(nodes)
    A=sparse.csr_matrix((w,(a,b)),shape=(n,n));return A,nodes,idx


def undirected_edges(edges,*,cost_col='cost',duplicates='min',drop_self_loops=True):
    """One row per unordered node pair (source < target as strings), other columns kept.

    Rows of the same pair are combined: ``cost_col`` with ``duplicates``, every
    other column from the row holding the kept value (first row on ties).
    """
    if duplicates not in {'min','max','first'}:
        raise ValueError("duplicates must be 'min', 'max' or 'first' for row-preserving dedupe")
    d=pd.DataFrame(edges).copy()
    if not {'source','target'}.issubset(d.columns):
        raise ValueError('edges need source and target columns')
    s=d['source'].astype(str);t=d['target'].astype(str)
    d['source']=np.where(s<=t,s,t);d['target']=np.where(s<=t,t,s)
    if drop_self_loops:d=d[d.source!=d.target]
    if duplicates!='first' and cost_col in d:
        d=d.sort_values(cost_col,ascending=(duplicates=='min'),kind='stable')
    return d.drop_duplicates(['source','target'],keep='first').reset_index(drop=True)


def degree_preserving_rewire(edges,*,n_swaps=None,random_state=None,max_tries=None):
    """Degree-preserving double-edge swaps that carry every edge attribute.

    Edges ``(a,b,attrs1),(c,d,attrs2)`` become ``(a,d,attrs1),(c,b,attrs2)``, so
    node degrees and the multiset of costs/conductances are unchanged and no
    attribute is lost (``networkx.double_edge_swap`` drops them, giving NaN costs).
    Self-loops and duplicate pairs are never created.

    Returns
    -------
    (pandas.DataFrame, int)
        Rewired undirected edge table and the number of successful swaps.
    """
    d=undirected_edges(edges,duplicates='first')
    m=len(d)
    if m<2:return d,0
    nodes=pd.Index(pd.unique(np.r_[d.source.to_numpy(),d.target.to_numpy()]))
    u=nodes.get_indexer(d.source).astype(np.int64);v=nodes.get_indexer(d.target).astype(np.int64)
    pairs={(min(x,y),max(x,y)) for x,y in zip(u.tolist(),v.tolist())}
    target=2*m if n_swaps is None else int(n_swaps)
    tries=20*target if max_tries is None else int(max_tries)
    rng=np.random.default_rng(random_state);done=0;chunk=65536;draws=flips=None
    for k in range(tries):
        if done>=target:break
        if k%chunk==0:  # bounded memory for large graphs
            draws=rng.integers(m,size=(chunk,2));flips=rng.random(chunk)<.5
        i,j=int(draws[k%chunk,0]),int(draws[k%chunk,1])
        if i==j:continue
        a,b=int(u[i]),int(v[i]);c,e=int(u[j]),int(v[j])
        if flips[k%chunk]:c,e=e,c
        if a==e or c==b:continue
        k1=(min(a,e),max(a,e));k2=(min(c,b),max(c,b))
        if k1==k2 or k1 in pairs or k2 in pairs:continue
        pairs.discard((min(a,b),max(a,b)));pairs.discard((min(c,e),max(c,e)))
        pairs.add(k1);pairs.add(k2)
        u[i],v[i]=a,e;u[j],v[j]=c,b;done+=1
    out=d.copy();out['source']=nodes[u].to_numpy();out['target']=nodes[v].to_numpy()
    return out,done

def network_proximity(edges,set_a,set_b,*,n_perm=1000,random_state=0,degree_matched=True):
    """Estimate graph distance enrichment between selected node sets under matched null samples.

    Parameters
    ----------
    edges : sequence or mapping or None
        Graph adjacency/path specification or edge-aligned values. Node pairs must match the
        graph's trait/gene identifiers; None imposes no optional constraint/annotation.

    set_a : object (see the cited input contract)
        Input for the operation ``map(str, set_a)``. See
        ``vigor.network.sparse.network_proximity`` and its caller for the scientific
        representation; the shown operation constrains the required type/shape.

    set_b : object (see the cited input contract)
        Input for the operation ``map(str, set_b)``. See
        ``vigor.network.sparse.network_proximity`` and its caller for the scientific
        representation; the shown operation constrains the required type/shape.

    n_perm : int
        Number of random permutations used to estimate the null/evidence quantity. Nonnegative
        counts control Monte Carlo work; zero disables permutation where supported. Default:
        ``1000``.

    random_state : int or None
        Seed controlling randomized sampling, folds or projections for reproducibility. None
        uses the selected random-number backend without a fixed seed. Default: ``0``.

    degree_matched : bool
        Input for the operation ``bool(degree_matched)``. See
        ``vigor.network.sparse.network_proximity`` and its caller for the scientific
        representation; the shown operation constrains the required type/shape. Default:
        ``True``.

    Returns
    -------
    dict
        Result fields: ``observed``, ``null_mean``, ``null_sd``, ``z``, ``empirical_p``, ``degree_matched``. Field arrays preserve the corresponding input axis order.
    """
    A,nodes,idx=edge_table_to_csr(edges);ia=[idx[x] for x in map(str,set_a) if x in idx];ib=[idx[x] for x in map(str,set_b) if x in idx]
    if not ia or not ib:raise ValueError('both node sets need graph nodes')
    D=dijkstra(A,indices=ia,directed=False);obs=float(np.nanmean(np.nanmin(D[:,ib],axis=1)))
    rng=np.random.default_rng(random_state);deg=np.diff(A.indptr);null=[]
    for _ in range(int(n_perm)):
        if degree_matched:
            samp=[]
            for j in ib:
                q=np.flatnonzero((np.abs(deg-deg[j])<=max(1,int(.1*max(deg[j],1)))) & (np.arange(len(deg))!=j))
                if len(q)==0: q=np.flatnonzero(np.arange(len(deg))!=j)
                samp.append(int(rng.choice(q)))
        else:samp=rng.choice(len(nodes),len(ib),replace=False)
        null.append(float(np.nanmean(np.nanmin(D[:,samp],axis=1))))
    null=np.asarray(null);z=(obs-null.mean())/max(null.std(ddof=1),1e-12);p=(1+np.sum(null<=obs))/(len(null)+1)
    return {'observed':obs,'null_mean':float(null.mean()),'null_sd':float(null.std(ddof=1)),'z':float(z),'empirical_p':float(p),'degree_matched':bool(degree_matched)}
