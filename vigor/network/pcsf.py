"""Prize-collecting Steiner forests (PCSF) for network prioritisation.

Units: prizes and edge costs live on the same scale (log-odds when prizes come
from log Bayes factors and costs from ``-log confidence``). A zero prize always
stays zero, so only real terminals attract the forest. The forest size is set
by a virtual root whose edges cost ``omega`` (OmicsIntegrator2 style): every
tree hangs from the root through one omega edge, so a new tree is opened only
when it collects more than ``omega``. ``degree_penalty`` adds
``gamma * (log d_u + log d_v) / 2`` to every edge cost to discourage hubs.
"""
from __future__ import annotations
from dataclasses import dataclass,field
import numpy as np,pandas as pd
from .sparse import edge_table_to_csr,undirected_edges,degree_preserving_rewire

_ROOT='__pcsf_virtual_root__'
_PRIZE_ALIASES={'softplus':'cap','softplus_cap':'cap',None:'none'}
_PRIZE_MODES=('none','cap','log1p','logbf','logodds')


@dataclass
class NetworkPrioritizationResult:
    """Selected PCSF nodes/edges with the optimised objective.

    Attributes
    ----------
    nodes : pandas.DataFrame
        ``node``, ``prize`` (transformed) and ``terminal`` (prize > 0).
    edges : pandas.DataFrame
        ``source``, ``target``, ``cost`` (optimised, incl. degree penalty) and
        ``base_cost`` (input cost). Virtual-root edges are removed.
    objective : float
        Sum of selected prizes minus selected edge costs (forest objective; the
        rooted objective subtracting ``omega`` per tree is in ``metadata``).
    method : str
        Solver used.
    metadata : dict
        Prize transform, ``omega``, ``degree_penalty``, ``n_trees``,
        ``n_terminals``, ``n_steiner`` and ``steiner_terminal_ratio``.
    warnings : list of str
        Approximation and saturation notes.
    """
    nodes: pd.DataFrame
    edges: pd.DataFrame
    objective: float
    method: str
    metadata: dict=field(default_factory=dict)
    warnings: list[str]=field(default_factory=list)


def _transform_prizes(prizes,mode='cap',cap_quantile=.995,beta=1.0,tau=0.0):
    """Map raw node scores to nonnegative prizes; a zero or negative score stays 0.

    Modes
    -----
    none     max(0, x).
    cap      max(0, x), positives winsorised at the ``cap_quantile`` of the
             positive prizes (zeros do not move the quantile).
    log1p    log(1 + max(0, x)).
    logbf    beta * max(0, x - tau) for x = log Bayes factor.
    logodds  beta * max(0, logit(x) - tau) for x a probability (e.g. PIP);
             x = 0 gives 0.
    ``softplus``/``softplus_cap`` are accepted as aliases of ``cap``: the old
    robust-z softplus turned every zero prize into a 0.693 terminal whenever
    most prizes were zero.
    """
    m=_PRIZE_ALIASES.get(mode,mode)
    if m not in _PRIZE_MODES:raise ValueError(f'prize_transform must be one of {_PRIZE_MODES}')
    if not np.isfinite(beta) or beta<=0:raise ValueError('prize_beta must be positive and finite')
    if not np.isfinite(tau):raise ValueError('prize_tau must be finite')
    s=pd.Series(prizes,dtype=float).replace([np.inf,-np.inf],np.nan).fillna(0.0)
    raw=s.to_numpy(float);pos=np.clip(raw,0,None);cap=None
    if m=='none':out=pos
    elif m=='cap':
        out=pos.copy();live=out>0
        if live.sum()>=2:
            cap=float(np.quantile(out[live],float(cap_quantile)));out=np.minimum(out,cap)
    elif m=='log1p':out=np.log1p(pos)
    elif m=='logbf':out=beta*np.clip(raw-tau,0,None)
    else:
        if np.any((raw<0)|(raw>1)):raise ValueError("prize_transform='logodds' needs probabilities in [0,1]")
        p=np.clip(raw,1e-12,1-1e-12);lo=np.log(p)-np.log1p(-p)
        out=np.where(raw>0,beta*np.clip(lo-tau,0,None),0.0)
    meta={'transform':m,'cap_quantile':float(cap_quantile),'cap':cap,'beta':float(beta),'tau':float(tau),
          'raw_max':float(np.nanmax(raw)) if len(raw) else 0.,'transformed_max':float(out.max()) if len(out) else 0.,
          'n_terminals':int((out>0).sum())}
    return pd.Series(out,index=s.index.map(str)),meta


def edge_costs_from_evidence(edges,*,confidence_col='confidence',type_col='type',type_weights=None,
                             floor=1e-12):
    """Combine per-evidence edge rows into one confidence, conductance and cost per pair.

    Each row ``k`` of a pair contributes ``c_k = conf_k ** w_type(k)`` (weight 1
    for unlisted types; ``w = 0`` makes that type certain, larger ``w`` trusts it
    less). Rows are combined by noisy-OR, ``conf = 1 - prod_k (1 - c_k)``, which
    increases with every added line of evidence (summing ``-log conf_k`` would
    instead make better-supported edges more expensive). Returns one undirected
    row per pair with ``confidence``, ``conductance`` (= confidence, the circuit
    transmission) and ``cost = -log(confidence)`` (the PCSF cost of the same
    lossy edge). Rows without ``confidence_col`` use ``exp(-cost)``.
    """
    d=pd.DataFrame(edges).copy()
    if not {'source','target'}.issubset(d.columns):raise ValueError('edges need source and target')
    if confidence_col in d:conf=pd.to_numeric(d[confidence_col],errors='coerce').to_numpy(float)
    elif 'cost' in d:conf=np.exp(-pd.to_numeric(d['cost'],errors='coerce').to_numpy(float))
    else:conf=np.ones(len(d))
    if not np.isfinite(conf).all() or np.any((conf<0)|(conf>1)):
        raise ValueError('edge confidences must lie in [0,1]')
    if type_weights:
        if type_col not in d:raise ValueError(f'type_weights need a {type_col!r} column')
        w=d[type_col].astype(str).map({str(k):float(v) for k,v in type_weights.items()}).fillna(1.0).to_numpy(float)
        if np.any(w<0) or not np.isfinite(w).all():raise ValueError('type weights must be finite and >= 0')
        conf=np.power(conf,w)
    s=d['source'].astype(str);t=d['target'].astype(str)
    key=pd.DataFrame({'source':np.where(s<=t,s,t),'target':np.where(s<=t,t,s),
                      'log_miss':np.log1p(-np.minimum(conf,1-1e-15))})
    key=key[key.source!=key.target]
    g=key.groupby(['source','target'],sort=False).agg(log_miss=('log_miss','sum'),n_evidence=('log_miss','size')).reset_index()
    c=np.clip(-np.expm1(g.log_miss.to_numpy()),float(floor),1.0)
    g['confidence']=c;g['conductance']=c;g['cost']=-np.log(c)
    return g.drop(columns='log_miss')


def _prepare_edges(edges,degree_penalty=0.0):
    """Deduplicate (min cost), validate and add the hub cost gamma*(log d_u+log d_v)/2."""
    d=pd.DataFrame(edges)
    if not {'source','target','cost'}.issubset(d.columns):
        raise ValueError('edges must have source, target, cost columns')
    if d[['source','target']].isna().any().any():raise ValueError('graph nodes cannot be missing')
    d=undirected_edges(d[['source','target','cost']],duplicates='min')
    c=pd.to_numeric(d.cost,errors='coerce').to_numpy(float)
    if not np.isfinite(c).all() or np.any(c<0):raise ValueError('edge costs must be finite and nonnegative')
    if not np.isfinite(degree_penalty) or degree_penalty<0:raise ValueError('degree_penalty must be >= 0')
    d=d.assign(base_cost=c,cost=c)
    if degree_penalty>0 and len(d):
        deg=pd.concat([d.source,d.target]).value_counts()
        ld=np.log(deg.reindex(d.source).to_numpy(float))+np.log(deg.reindex(d.target).to_numpy(float))
        d['cost']=c+float(degree_penalty)*0.5*ld
    return d


def _forest_stats(nodes,edges):
    """Number of trees among the selected nodes/edges."""
    if not len(nodes):return 0
    parent={v:v for v in nodes.node.astype(str)}
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    pairs=zip(edges.source.astype(str),edges.target.astype(str)) if len(edges) else []
    for a,b in pairs:
        parent.setdefault(a,a);parent.setdefault(b,b)
        ra,rb=find(a),find(b)
        if ra!=rb:parent[ra]=rb
    return len({find(v) for v in parent})


def _greedy_path_union(edges,prizes,root=None):
    """Connected positive-gain tree (heuristic; no PCST optimality guarantee).

    Starting from a root, repeatedly attach the shortest path to the outside
    node whose path adds the largest positive prize-minus-cost gain. Without
    ``root`` the best of up to 16 high-prize roots (plus the best node of each
    component) is kept. ``edges`` are already deduplicated and validated.
    """
    import networkx as nx
    pp=pd.Series(prizes,dtype=float).copy();pp.index=pp.index.map(str)
    if not pp.index.is_unique or not np.isfinite(pp.to_numpy()).all() or (pp<0).any():
        raise ValueError('vertex prizes must be unique, finite and nonnegative')
    graph=nx.Graph();graph.add_nodes_from(pp.index)
    for a,b,w in edges[['source','target','cost']].itertuples(index=False,name=None):
        graph.add_edge(str(a),str(b),cost=float(w))
    empty=(pd.DataFrame(columns=['node','prize']),pd.DataFrame(columns=['source','target','cost']),0.)
    if not graph.number_of_nodes() or not (pp>0).any():return empty
    pp=pp.reindex(sorted(graph.nodes),fill_value=0.)
    if root is not None:
        roots=[str(root)]
    else:
        positive=pp[pp>0].sort_values(ascending=False,kind='stable');roots=list(positive.index[:16])
        for comp in nx.connected_components(graph):
            best=max(comp,key=lambda v:(float(pp.loc[v]),v))
            if pp.loc[best]>0 and best not in roots:roots.append(best)
    best_obj=0.;best_nodes=set();best_edges=set()
    for r in roots:
        nodes={str(r)};tree=set()
        while True:
            _,paths=nx.multi_source_dijkstra(graph,nodes,weight='cost')
            best_delta=1e-12;best_path=None
            for dst,path in paths.items():
                if dst in nodes:continue
                fresh=[v for v in path if v not in nodes]
                if not fresh:continue
                segment={tuple(sorted((a,b))) for a,b in zip(path,path[1:])}-tree
                delta=sum(float(pp.loc[v]) for v in fresh)-sum(float(graph[u][v]['cost']) for u,v in segment)
                if delta>best_delta:best_delta=delta;best_path=path
            if best_path is None:break
            nodes.update(best_path)
            tree.update(tuple(sorted((a,b))) for a,b in zip(best_path,best_path[1:]))
        objective=sum(float(pp.loc[v]) for v in nodes)-sum(float(graph[u][v]['cost']) for u,v in tree)
        if objective>best_obj+1e-12 or (root is not None and objective>0):
            best_obj=objective;best_nodes=nodes;best_edges=tree
    nd=pd.DataFrame([{'node':v,'prize':float(pp.loc[v])} for v in sorted(best_nodes)],columns=['node','prize'])
    ed=pd.DataFrame([{'source':u,'target':v,'cost':float(graph[u][v]['cost'])} for u,v in sorted(best_edges)],
                    columns=['source','target','cost'])
    return nd,ed,float(best_obj)


def _native_pcst(edges,prizes,num_clusters=1,pruning='strong',omega=None):
    """pcst_fast on prepared edges; with ``omega`` a virtual root makes it a forest."""
    try:from pcst_fast import pcst_fast
    except ImportError as e:raise ImportError('pcst_fast is required for method="pcst_fast"; install VIGOR[network]') from e
    pruning=str(pruning).lower()  # the C++ parser is case-sensitive lowercase
    if pruning not in {'none','simple','gw','strong'}:raise ValueError("pruning must be none, simple, gw or strong")
    nodes=sorted(set(edges.source.astype(str))|set(edges.target.astype(str))|set(prizes.index[prizes>0].astype(str)))
    idx={n:i for i,n in enumerate(nodes)}
    pairs=np.column_stack([edges.source.astype(str).map(idx).to_numpy(np.int64),
                           edges.target.astype(str).map(idx).to_numpy(np.int64)]) if len(edges) else np.zeros((0,2),np.int64)
    costs=edges.cost.to_numpy(float);p=prizes.reindex(nodes).fillna(0.0).to_numpy(float);n_real=len(costs)
    if omega is None:
        verts,eidx=pcst_fast(pairs,p,costs,-1,int(num_clusters),pruning,0)
    else:
        root=len(nodes);term=np.flatnonzero(p>0)
        pairs=np.vstack([pairs,np.column_stack([np.full(len(term),root,np.int64),term.astype(np.int64)])])
        costs=np.r_[costs,np.full(len(term),float(omega))];p=np.r_[p,0.0]
        # The binding requires num_clusters=1 when rooted; one tree hangs from the root.
        verts,eidx=pcst_fast(pairs,p,costs,root,1,pruning,0)
        verts=np.asarray(verts);eidx=np.asarray(eidx)
        verts=verts[verts!=root];eidx=eidx[eidx<n_real]
    verts=np.asarray(verts,np.int64);eidx=np.asarray(eidx,np.int64)
    nd=pd.DataFrame({'node':[nodes[i] for i in verts],'prize':p[verts]})
    ed=edges.iloc[eidx].reset_index(drop=True) if len(eidx) else edges.iloc[:0].copy()
    return nd,ed


def prize_collecting_steiner_forest(edges,prizes,*,method='pcst_fast',prize_transform='cap',
                                    prize_cap_quantile=.995,prize_beta=1.0,prize_tau=0.0,
                                    omega=None,degree_penalty=0.0,**kwargs):
    """Prize-collecting Steiner forest on an undirected edge table.

    Parameters
    ----------
    edges : DataFrame
        ``source``, ``target``, ``cost`` (finite, >= 0). Duplicate or reversed
        rows of a pair keep the smallest cost. Build costs from evidence with
        :func:`edge_costs_from_evidence`.
    prizes : Series
        Node scores; transformed by ``prize_transform`` (see
        :func:`_transform_prizes`) with ``prize_beta``/``prize_tau``. Put prizes
        on locus/credible-set nodes rather than genes.
    method : {'pcst_fast', 'greedy'}
        Exact-style GW solver (``VIGOR[network]``) or the connected
        positive-gain heuristic.
    omega : float or None
        Virtual-root edge cost. None returns a single tree (``num_clusters``
        trees for pcst_fast); a value returns a forest whose tree count is set by
        the data: a tree is kept only if it collects more than ``omega``.
    degree_penalty : float
        ``gamma`` in ``cost + gamma*(log d_u + log d_v)/2`` (hub penalty).
    **kwargs
        ``num_clusters`` and ``pruning`` for pcst_fast.

    Returns
    -------
    NetworkPrioritizationResult
    """
    if omega is not None and (not np.isfinite(omega) or omega<=0):raise ValueError('omega must be positive')
    ps2,meta=_transform_prizes(prizes,prize_transform,prize_cap_quantile,prize_beta,prize_tau)
    ed0=_prepare_edges(edges,degree_penalty)
    warns=[]
    if method in {'pcst_fast','native'}:
        if omega is not None and int(kwargs.get('num_clusters',1))!=1:
            raise ValueError('omega sets the number of trees; do not also pass num_clusters')
        nd,ed=_native_pcst(ed0,ps2,omega=omega,**kwargs)
    elif method in {'greedy','legacy'}:
        if int(kwargs.pop('num_clusters',1))!=1:
            raise ValueError('greedy supports one tree; use omega for a forest or install pcst_fast '
                             'for multi-cluster PCSF')
        if kwargs:raise ValueError('unsupported greedy options: '+','.join(sorted(kwargs)))
        if omega is None:
            nd,ed,_=_greedy_path_union(ed0,ps2)
        else:
            term=ps2.index[ps2>0]
            aug=pd.concat([ed0[['source','target','cost']],
                           pd.DataFrame({'source':_ROOT,'target':term,'cost':float(omega)})],ignore_index=True)
            nd,ed,_=_greedy_path_union(aug,pd.concat([ps2,pd.Series({_ROOT:0.0})]),root=_ROOT)
            nd=nd[nd.node!=_ROOT];ed=ed[(ed.source!=_ROOT)&(ed.target!=_ROOT)]
        ed=ed.merge(ed0[['source','target','base_cost']],on=['source','target'],how='left') if len(ed) else ed0.iloc[:0].copy()
        warns.append('greedy is a connected positive-gain approximation; no PCST optimality guarantee')
    else:raise ValueError("method must be 'pcst_fast' or 'greedy'")
    nd=nd.reset_index(drop=True).assign(terminal=lambda x:x.prize>0)
    ed=ed.reset_index(drop=True)
    cost=float(ed.cost.sum()) if len(ed) else 0.;obj=float(nd.prize.sum())-cost
    n_trees=_forest_stats(nd,ed);n_term=int(nd.terminal.sum());n_steiner=int(len(nd)-n_term)
    if meta['cap'] is not None and meta['raw_max']>meta['cap']:
        warns.append(f"positive prizes above the {meta['cap_quantile']} quantile were capped at {meta['cap']:.4g}")
    md={'prize_transform':meta,'omega':omega,'degree_penalty':float(degree_penalty),'n_trees':n_trees,
        'n_terminals':n_term,'n_steiner':n_steiner,
        'steiner_terminal_ratio':float(n_steiner/n_term) if n_term else np.nan,
        'rooted_objective':obj-(float(omega)*n_trees if omega is not None else 0.),
        'objective_base_cost':float(nd.prize.sum())-(float(ed.base_cost.sum()) if len(ed) else 0.)}
    return NetworkPrioritizationResult(nd,ed,obj,method,md,warns)


def prioritize_network(*args,**kwargs):
    """Alias of :func:`prize_collecting_steiner_forest`."""
    return prize_collecting_steiner_forest(*args,**kwargs)


def pcsf_stability(edges,prizes,*,n_boot=100,prize_noise=.1,edge_noise=.1,random_state=0,
                   prize_transform='cap',prize_cap_quantile=.995,prize_beta=1.0,prize_tau=0.0,
                   noise_sd=None,**kwargs):
    """Robustness of the PCSF to prize and edge-cost perturbation (not a null test).

    Prizes are transformed once; each replicate multiplies the positive prizes
    by ``exp(N(0, prize_noise))`` (zero prizes stay zero, so no new terminals
    appear) and every edge cost by ``exp(N(0, edge_noise))``, then re-solves
    with ``prize_transform='none'``. ``noise_sd`` is a deprecated alias of
    ``prize_noise``. Remaining keywords go to the solver (``omega``,
    ``degree_penalty``, ``method``, ...).

    Returns
    -------
    dict
        ``node_frequency``, ``edge_frequency``, ``objective``, ``n_trees``, ``kind``.
    """
    if noise_sd is not None:prize_noise=noise_sd
    rng=np.random.default_rng(random_state)
    p,_=_transform_prizes(prizes,prize_transform,prize_cap_quantile,prize_beta,prize_tau)
    base=_prepare_edges(edges)[['source','target','cost']]
    node_cnt={};edge_cnt={};obj=[];trees=[]
    for _ in range(int(n_boot)):
        pp=p*np.exp(rng.normal(0.,float(prize_noise),len(p)))
        ee=base.assign(cost=base.cost.to_numpy()*np.exp(rng.normal(0.,float(edge_noise),len(base))))
        r=prize_collecting_steiner_forest(ee,pp,prize_transform='none',**kwargs)
        obj.append(r.objective);trees.append(r.metadata['n_trees'])
        for n in r.nodes.node.astype(str):node_cnt[n]=node_cnt.get(n,0)+1
        sel=zip(r.edges.source.astype(str),r.edges.target.astype(str)) if len(r.edges) else []
        for a,b in sel:
            k=(a,b);edge_cnt[k]=edge_cnt.get(k,0)+1
    nf=pd.Series({k:v/int(n_boot) for k,v in node_cnt.items()},dtype=float).sort_values(ascending=False)
    ef=pd.Series({f'{a}|{b}':v/int(n_boot) for (a,b),v in edge_cnt.items()},dtype=float).sort_values(ascending=False)
    return {'node_frequency':nf,'edge_frequency':ef,'objective':np.asarray(obj),'n_trees':np.asarray(trees),
            'kind':'robustness_not_null'}


def network_null_test(edges,prizes,*,n_perm=1000,random_state=0,method='pcst_fast',null='prize_permutation',
                      degeneracy_tol=1e-12,min_distinct=3,max_rewire_attempts=20,**kwargs):
    """Empirical null for the PCSF objective.

    ``null='prize_permutation'`` permutes prizes over nodes;
    ``null='degree_rewire'`` uses degree-preserving double-edge swaps that carry
    each edge's cost (:func:`degree_preserving_rewire`), so the null keeps the
    degree sequence and the cost distribution. A rewire that makes no swap is
    counted as failed, never replaced by the observed graph. Degenerate nulls
    return NaN p/z.
    """
    rng=np.random.default_rng(random_state);p=pd.Series(prizes,dtype=float)
    obs=prize_collecting_steiner_forest(edges,p,method=method,**kwargs)
    vals=[];failed_rewires=0
    if null not in {'prize_permutation','degree_rewire'}:raise ValueError('null must be prize_permutation or degree_rewire')
    base=_prepare_edges(edges)[['source','target','cost']] if null=='degree_rewire' else None
    for _ in range(int(n_perm)):
        if null=='prize_permutation':
            pe=pd.Series(rng.permutation(p.to_numpy()),index=p.index);ee=edges
        else:
            ee=None
            for _attempt in range(max(1,int(max_rewire_attempts))):
                cand,done=degree_preserving_rewire(base,random_state=int(rng.integers(2**31-1)))
                if done>0:ee=cand;break
            if ee is None:failed_rewires+=1;continue
            pe=p
        vals.append(prize_collecting_steiner_forest(ee,pe,method=method,**kwargs).objective)
    vals=np.asarray(vals,float)
    if len(vals)==0:
        return {'observed':obs,'null_objective':vals,'empirical_p':np.nan,'z':np.nan,'null':null,
                'null_sd':np.nan,'null_n_distinct':0,'n_valid':0,'failed_rewires':int(failed_rewires),
                'degenerate':True,'warning':'no valid null replicates'}
    sd=float(vals.std(ddof=1)) if len(vals)>1 else 0.0
    nd=int(np.unique(np.round(vals,12)).size)
    degenerate=(not np.isfinite(sd)) or sd<=float(degeneracy_tol) or nd<min(int(min_distinct),len(vals))
    if degenerate:emp=np.nan;z=np.nan;warning='degenerate null objective distribution; significance is undefined'
    else:emp=(1+np.sum(vals>=obs.objective))/(len(vals)+1);z=(obs.objective-vals.mean())/sd;warning=None
    return {'observed':obs,'null_objective':vals,'empirical_p':float(emp) if np.isfinite(emp) else np.nan,
            'z':float(z) if np.isfinite(z) else np.nan,'null':null,'null_sd':sd,
            'null_n_distinct':nd,'n_valid':int(len(vals)),'failed_rewires':int(failed_rewires),
            'degenerate':bool(degenerate),'warning':warning}


def diffuse_scores(edges,prizes,*,alpha=.85,maxiter=200,tol=1e-10):
    """Random-walk-with-restart diffusion on the unweighted graph (restart 1 - alpha)."""
    A,nodes,idx=edge_table_to_csr(edges);A=A.copy();A.data=np.ones_like(A.data);deg=np.asarray(A.sum(1)).ravel()
    P=A.multiply(1/np.maximum(deg,1)[:,None]);p=pd.Series(prizes).reindex(nodes).fillna(0).to_numpy(float);x=p.copy()
    for _ in range(int(maxiter)):
        xn=(1-alpha)*p+alpha*np.asarray(P@x).ravel()
        if np.linalg.norm(xn-x)<=tol*max(np.linalg.norm(x),1):x=xn;break
        x=xn
    return pd.Series(x,index=nodes,name='diffused_score')


__all__=['NetworkPrioritizationResult','prize_collecting_steiner_forest','prioritize_network','pcsf_stability',
         'network_null_test','diffuse_scores','edge_costs_from_evidence']
