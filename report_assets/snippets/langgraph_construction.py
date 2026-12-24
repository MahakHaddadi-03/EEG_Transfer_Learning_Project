    def report(state):
        return {"decision_log": [{"node": "report", "status": state.get("status"),
                                  "strategy": state.get("selection", {}).get("strategy")}]}

    g = StateGraph(AgentState)
    g.add_node("validate_input", validate_input)
    g.add_node("extract_features", extract_features)
    g.add_node("select_strategy", select_strategy)
    for f in families:
        g.add_node(f"execute_{f}", executors[f])
    g.add_node("evaluate", evaluate)
    g.add_node("report", report)
    g.add_edge(START, "validate_input")
    g.add_conditional_edges("validate_input",
                            lambda s: "extract_features" if s["validation"]["ok"] else "report",
                            {"extract_features": "extract_features", "report": "report"})
    g.add_edge("extract_features", "select_strategy")
    g.add_conditional_edges("select_strategy", lambda s: f"execute_{s['selection']['strategy']}",
                            {f"execute_{f}": f"execute_{f}" for f in families})
    for f in families:
        g.add_edge(f"execute_{f}", "evaluate")
    g.add_edge("evaluate", "report")
    g.add_edge("report", END)
    compiled = g.compile()
