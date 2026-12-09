document.documentElement.lang = "pt-BR";

const controlLabels = {
  "new-chat-button": "Nova conversa",
  "chat-settings-open-modal": "Configurações do chat",
  "chat-submit": "Enviar mensagem",
  "chat-input": "Digite sua pergunta",
  "theme-toggle": "Alternar tema",
};

function labelChatControls() {
  for (const [id, label] of Object.entries(controlLabels)) {
    const control = document.getElementById(id);
    if (control && control.getAttribute("aria-label") !== label) {
      control.setAttribute("aria-label", label);
    }
  }
}

labelChatControls();
new MutationObserver(labelChatControls).observe(document.body, {
  attributes: true,
  attributeFilter: ["aria-label"],
  childList: true,
  subtree: true,
});
