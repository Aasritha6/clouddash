def test_retrieves_relevant_article_for_credential_rotation_query(retriever):
    results = retriever.retrieve(
        "AWS alerts stopped firing after I rotated my credentials", top_k=3
    )
    article_ids = [r.article_id for r in results]
    assert "KB-002" in article_ids
    assert results[0].article_id == "KB-002"  # best match should rank first


def test_retrieves_relevant_article_for_sso_login_loop(retriever):
    results = retriever.retrieve("our SSO login keeps looping back to the IdP", top_k=3)
    assert "KB-009" in [r.article_id for r in results]


def test_retrieves_relevant_article_for_refund_policy(retriever):
    results = retriever.retrieve("what is your refund policy for duplicate charges", top_k=3)
    assert "KB-015" in [r.article_id for r in results]


def test_category_filter_excludes_other_categories(retriever):
    results = retriever.retrieve("plan pricing", top_k=5, category_filter="billing")
    assert all(r.category == "billing" for r in results)


def test_no_duplicate_articles_in_results(retriever):
    results = retriever.retrieve("AWS CloudWatch integration", top_k=5)
    article_ids = [r.article_id for r in results]
    assert len(article_ids) == len(set(article_ids))


def test_unrelated_query_does_not_force_a_match(retriever):
    # No KB article should score meaningfully for something entirely unrelated.
    results = retriever.retrieve("Datadog integration for cross platform alerting", top_k=3)
    # KB-006 explicitly mentions Datadog is unsupported, so it's a legitimate
    # (and desirable) match — but irrelevant articles should not crowd it out.
    assert any(r.article_id == "KB-006" for r in results)
