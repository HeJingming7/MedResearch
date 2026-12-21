"""Counts from persisted, validated PMID sets; never from model count claims."""
def update_paper_progress(w):
    if w.mode != 'pubmed': return
    p=w.evidence_progress
    retrieval=p.get('retrieval', {})
    def ids(values): return sorted(set(values or []))
    saved=ids(retrieval.get('evidence_saved_pmids', []))
    # Legacy records may only expose the reference; do not invent fetched counts.
    if not saved and w.evidence_reference:
        saved=ids(w.evidence_reference.get('pmids', [])) if w.evidence_reference.get('document_count')==len(w.evidence_reference.get('pmids', [])) else []
    research=ids(p.get('research',{}).get('processed_pmids', []))
    audits=p.get('review',{}).get('batch_reviews', [])
    approved=ids([x for a in audits if a.get('status')=='approved' and not a.get('error') for x in a.get('reviewed_pmids',[])])
    research=ids(set(research)&set(saved))
    approved=ids(set(approved)&set(research))
    analysis=p.get('analysis',{})
    included=ids(analysis.get('processed_pmids',[])) if w.include_analysis and analysis.get('complete') and not analysis.get('error') else []
    w.paper_sets=dict(retrieved=ids(retrieval.get('retrieved_pmids',p.get('research_mcp',{}).get('retrieval',{}).get('pmids',[]))),
        fetched=ids(retrieval.get('fetched_pmids',[])),evidence_saved=saved,
        research_completed=research,review_approved=approved,
        analysis_included=ids(set(included)&set(approved)))
    stage='analysis_included' if w.include_analysis else 'review_approved'
    w.target_met=(len(w.paper_sets[stage]) >= w.target_papers) if w.target_papers is not None else None
    meta=w.plan.get('subtasks',[{}])[0].get('metadata',{})
    w.paper_progress={**{k:len(v) for k,v in w.paper_sets.items()},'requested_target':w.target_papers,
        'retrieval_limit':meta.get('max_results',10),'target_stage':stage,
        'analysis_status':('not_executed' if not w.subtasks.get('analysis',{}).get('run_id') else w.subtasks['analysis']['status']),
        'business_success':w.status=='completed' and w.target_met is not False}
    reasons=[]
    for name in ('research','review','analysis'):
        info=p.get(name,{})
        for rejected in info.get('rejected_batches', []):
            reasons.append(dict(stage=name, reason=rejected['error'], kind='isolated_batch_rejection',
                                affected_pmids=ids(rejected['pmids']), batch_index=rejected['index']))
        if info.get('error'):
            attempted={x for a in info.get('batch_attempts',[]) if a.get('status')!='validated' for x in a.get('pmids',[])}
            reasons.append(dict(stage=name,reason=info['error'],kind='shortfall' if info['error']=='TARGET_SHORTFALL' else 'execution_or_validation_failure',affected_pmids=ids(attempted)))
    if w.target_papers is not None and retrieval and len(saved)<w.target_papers:
        reasons.append(dict(stage='retrieval',reason='INSUFFICIENT_VALID_EVIDENCE',kind='shortfall',affected_pmids=ids(retrieval.get('missing_pmids',[])+retrieval.get('excluded_pmids',[])),
                            expansion_reason=retrieval.get('expansion_reason')))
    if w.target_met is False and w.status in ('completed','failed','partial_failed','interrupted'):
        reasons.append(dict(stage=stage,reason='TARGET_NOT_MET',kind='shortfall',affected_pmids=ids(set(saved)-set(w.paper_sets[stage]))))
    w.shortfall_reasons=reasons


def coverage_metadata(w):
    return dict(target_papers=w.target_papers,require_target=w.require_target,target_met=w.target_met,
                paper_progress=w.paper_progress,paper_sets=w.paper_sets,shortfall_reasons=w.shortfall_reasons)
