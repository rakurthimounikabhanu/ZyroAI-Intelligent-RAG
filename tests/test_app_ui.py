from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from rag_engine import PolicyRagEngine


class FakeRagEngine:
    def __init__(self):
        self.questions = []

    def get_policy_catalog(self):
        return PolicyRagEngine().get_policy_catalog()

    def ask(self, question, tracing_enabled=False):
        self.questions.append(question)
        return {
            "answer": f"Grounded response {len(self.questions)} [02_Leave_Policy.pdf - Page 2]",
            "sources": ["02_Leave_Policy.pdf - Page 2"],
            "retrieved_sources": [
                "02_Leave_Policy.pdf - Page 2",
                "01_Employee_Handbook.pdf - Page 2",
            ],
            "status": "answered",
            "trace_warning": None,
        }


def test_chat_controls_policy_search_and_settings():
    fake_engine = FakeRagEngine()
    suggestion_questions = {
        "suggestion_0_0": "What leave options and rules are available?",
        "suggestion_0_1": "How is compensation structured by grade?",
        "suggestion_1_0": "What health and insurance benefits are offered?",
        "suggestion_1_1": "What are the eligibility rules for working from home?",
        "suggestion_2_0": "What travel allowances apply to international trips?",
        "suggestion_2_1": "What policies should employees know about?",
    }

    with patch("rag_engine.get_rag_engine", return_value=fake_engine):
        app = AppTest.from_file("app.py", default_timeout=90).run()
        assert not app.exception
        conversation_ids = []

        for index, (key, question) in enumerate(suggestion_questions.items()):
            next(button for button in app.button if button.key == key).click().run()
            assert not app.exception
            assert fake_engine.questions[-1] == question
            conversation_id = app.session_state["active_conversation_id"]
            conversation_ids.append(conversation_id)
            assert any(item.label == "Policy pages cited in this answer" for item in app.expander)
            assert any(item.label == "Retrieved pages not cited in this answer" for item in app.expander)
            assert app.code[0].value.endswith("[02_Leave_Policy.pdf - Page 2]")
            assert app.get("download_button")[0].proto.url.startswith("/mock/media/")

            if index < len(suggestion_questions) - 1:
                next(button for button in app.button if button.label.endswith("New chat")).click().run()
                assert not app.exception

        first_id, active_id = conversation_ids[0], conversation_ids[-1]
        next(
            button
            for button in app.button
            if button.key == f"conversation_{first_id}"
        ).click().run()
        assert app.session_state["active_conversation_id"] == first_id
        next(
            button
            for button in app.button
            if button.key == f"conversation_{active_id}"
        ).click().run()
        assert app.session_state["active_conversation_id"] == active_id

        regenerate_key = f"regenerate_{active_id}_1"
        next(button for button in app.button if button.key == regenerate_key).click().run()
        assert len(fake_engine.questions) == 7
        assert app.code[0].value.endswith("[02_Leave_Policy.pdf - Page 2]")

        copy_panel = app.get("popover")
        assert len(copy_panel) == 1
        assert app.code[0].value.startswith("Grounded response 7")
        next(button for button in app.button if button.label == "Clear chat history").click().run()
        next(button for button in app.button if button.label == "Confirm clear").click().run()
        assert len(app.session_state["conversations"]) == 1
        assert not app.session_state["conversations"][app.session_state["active_conversation_id"]]["messages"]

        section = next(item for item in app.radio if item.label == "Workspace section")
        section.set_value("Policy explorer").run()
        next(item for item in app.text_input if item.label == "Search documents and policy text").set_value("maternity").run()
        assert any("1 of 11 policy documents" in item.value for item in app.caption)

        section = next(item for item in app.radio if item.label == "Workspace section")
        section.set_value("Settings").run()
        tracing = next(item for item in app.checkbox if item.label == "Enable privacy-safe LangSmith tracing")
        tracing.set_value(True).run()
        assert app.session_state["langsmith_tracing"] is True
        next(button for button in app.button if button.label.endswith("New chat")).click().run()
        assert app.session_state["current_view"] == "Chat"
        assert not app.exception
