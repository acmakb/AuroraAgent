const { createApp } = Vue;

createApp({
    data() {
        return {
            messages: [],
            userInput: '',
            isLoading: false,
            activeNav: 'newChat',
            abortController: null,
            sessionId: `session_${Date.now()}`,
            sessions: [],
            showHistorySidebar: false,
            isComposing: false,
            pendingChatFiles: [],
            chatAttachmentLimit: 6,
            chatAttachmentAccept: '.txt,.text,.md,.markdown,.json,.csv,.py,.js,.ts,.tsx,.sql,.html,.xml,.yaml,.yml,.toml,.log,.pdf,.doc,.docx,.xls,.xlsx',
            documents: [],
            documentsLoading: false,
            ingestionJobs: [],
            activeIngestionJob: null,
            jobPollTimer: null,
            mcpServers: [],
            mcpLoading: false,
            requireHitlApproval: false,
            knowledgeBases: [{ kb_id: 'default', name: '默认知识库', document_count: 0, chunk_count: 0, is_public: true }],
            selectedKbId: 'default',
            adminKbId: 'default',
            newKbForm: {
                name: '',
                description: '',
                is_public: true
            },
            metricsSummary: null,
            metricsLoading: false,
            selectedFile: null,
            isUploading: false,
            uploadProgress: '',
            token: localStorage.getItem('accessToken') || '',
            currentUser: null,
            authMode: 'login',
            authForm: {
                username: '',
                password: '',
                role: 'user',
                admin_code: ''
            },
            authLoading: false,
            sanitizerConfigured: false
        };
    },
    computed: {
        isAuthenticated() {
            return !!this.token && !!this.currentUser;
        },
        isAdmin() {
            return this.currentUser?.role === 'admin';
        }
    },
    async mounted() {
        this.configureMarked();
        this.configureSanitizer();
        if (this.token) {
            try {
                await this.fetchMe();
                await this.loadKnowledgeBases();
            } catch (_) {
                this.handleLogout();
            }
        }
    },
    methods: {
        configureMarked() {
            marked.setOptions({
                highlight(code, lang) {
                    const language = hljs.getLanguage(lang) ? lang : 'plaintext';
                    return hljs.highlight(code, { language }).value;
                },
                langPrefix: 'hljs language-',
                breaks: true,
                gfm: true
            });
        },

        configureSanitizer() {
            if (typeof window === 'undefined' || !window.DOMPurify || this.sanitizerConfigured) {
                return;
            }
            window.DOMPurify.addHook('afterSanitizeAttributes', (node) => {
                if (node.tagName === 'A' && node.hasAttribute('href')) {
                    const href = (node.getAttribute('href') || '').trim();
                    if (!/^(https?:\/\/|mailto:|#|\/(?!\/))/i.test(href)) {
                        node.removeAttribute('href');
                    } else {
                        node.setAttribute('target', '_blank');
                        node.setAttribute('rel', 'noopener noreferrer nofollow');
                    }
                }
            });
            this.sanitizerConfigured = true;
        },

        parseMarkdown(text) {
            const raw = text || '';
            // Fail-closed: if DOMPurify or marked failed to load (e.g., CDN blocked), never render unsanitized HTML.
            if (typeof window === 'undefined' || !window.DOMPurify || typeof marked === 'undefined') {
                return `<p>${this.escapeHtml(raw).replace(/\n/g, '<br>')}</p>`;
            }
            this.configureSanitizer();
            const rendered = marked.parse(raw);
            return window.DOMPurify.sanitize(rendered, {
                USE_PROFILES: { html: true },
                FORBID_TAGS: [
                    'style', 'script', 'iframe', 'object', 'embed',
                    'form', 'input', 'textarea', 'select', 'button',
                    'meta', 'link', 'base'
                ],
                FORBID_ATTR: [
                    'style', 'onerror', 'onload', 'onclick',
                    'onmouseover', 'onfocus', 'onblur', 'srcdoc'
                ],
                ALLOW_DATA_ATTR: false,
                ALLOWED_URI_REGEXP: /^(?:(?:https?|mailto):|[^a-z]|[a-z+.-]+(?:[^a-z+.\-:]|$))/i
            });
        },

        parseMarkdownWithCitations(text, citations) {
            const safeHtml = this.parseMarkdown(text);
            if (!Array.isArray(citations) || citations.length === 0 || typeof document === 'undefined') {
                return safeHtml;
            }
            const maxId = citations.length;
            const container = document.createElement('div');
            container.innerHTML = safeHtml;

            const skipTags = new Set(['CODE', 'PRE', 'A', 'BUTTON', 'SCRIPT', 'STYLE']);
            const walker = document.createTreeWalker(container, NodeFilter.SHOW_TEXT);
            const textNodes = [];
            let current;
            while ((current = walker.nextNode())) {
                let parent = current.parentElement;
                let skip = false;
                while (parent && parent !== container) {
                    if (skipTags.has(parent.tagName)) {
                        skip = true;
                        break;
                    }
                    parent = parent.parentElement;
                }
                if (!skip && /\[\d{1,2}\]/.test(current.nodeValue || '')) {
                    textNodes.push(current);
                }
            }

            for (const node of textNodes) {
                const value = node.nodeValue || '';
                const regex = /\[(\d{1,2})\]/g;
                let lastIndex = 0;
                let match;
                let changed = false;
                const frag = document.createDocumentFragment();

                while ((match = regex.exec(value)) !== null) {
                    const num = parseInt(match[1], 10);
                    if (num < 1 || num > maxId) {
                        continue;
                    }
                    changed = true;
                    if (match.index > lastIndex) {
                        frag.appendChild(document.createTextNode(value.slice(lastIndex, match.index)));
                    }
                    const btn = document.createElement('button');
                    btn.type = 'button';
                    btn.className = 'cite-badge';
                    btn.setAttribute('data-cite-id', String(num));
                    const citeObj = citations[num - 1] || {};
                    btn.title = `定位来源 [${num}]: ${citeObj.title || citeObj.filename || ''}`;
                    btn.textContent = `[${num}]`;
                    frag.appendChild(btn);
                    lastIndex = match.index + match[0].length;
                }

                if (changed) {
                    if (lastIndex < value.length) {
                        frag.appendChild(document.createTextNode(value.slice(lastIndex)));
                    }
                    node.parentNode?.replaceChild(frag, node);
                }
            }
            return container.innerHTML;
        },

        handleMessageClick(event, msgIndex) {
            const btn = event.target?.closest?.('.cite-badge');
            if (!btn) return;
            const citeId = parseInt(btn.getAttribute('data-cite-id') || '', 10);
            if (!citeId || !this.messages[msgIndex]) return;

            this.messages[msgIndex].citationsOpen = true;
            this.messages[msgIndex].highlightedCitationId = citeId;
            this.$nextTick(() => {
                const el = document.getElementById(`cite-${msgIndex}-${citeId}`);
                if (el) {
                    el.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                }
            });
            setTimeout(() => {
                if (this.messages[msgIndex] && this.messages[msgIndex].highlightedCitationId === citeId) {
                    this.messages[msgIndex].highlightedCitationId = null;
                }
            }, 3000);
        },

        formatCitationType(type) {
            const map = {
                kb: '知识库',
                web: '网页搜索',
                news: '最新新闻',
                webpage: '网页正文',
                attachment: '用户附件',
                weather: '实时天气'
            };
            return map[type] || '来源';
        },

        isSafeHttpUrl(url) {
            return typeof url === 'string' && /^https?:\/\//i.test(url.trim());
        },

        escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text || '';
            return div.innerHTML;
        },

        authHeaders(extra = {}) {
            const headers = { ...extra };
            if (this.token) {
                headers.Authorization = `Bearer ${this.token}`;
            }
            return headers;
        },

        async authFetch(url, options = {}) {
            const opts = { ...options };
            opts.headers = this.authHeaders(opts.headers || {});

            let response;
            try {
                response = await fetch(url, opts);
            } catch (error) {
                if (error instanceof TypeError) {
                    throw new Error('无法连接到后端服务，请确认 http://127.0.0.1:8000 正在运行');
                }
                throw error;
            }

            if (response.status === 401) {
                this.handleLogout();
                throw new Error('登录已过期，请重新登录');
            }
            return response;
        },

        async fetchMe() {
            const response = await this.authFetch('/auth/me');
            if (!response.ok) {
                throw new Error('认证失败');
            }
            this.currentUser = await response.json();
        },

        async handleAuthSubmit() {
            if (this.authLoading) return;

            const username = this.authForm.username.trim();
            const password = this.authForm.password.trim();
            if (!username || !password) {
                alert('用户名和密码不能为空');
                return;
            }

            this.authLoading = true;
            try {
                const endpoint = this.authMode === 'login' ? '/auth/login' : '/auth/register';
                const payload = { username, password };
                if (this.authMode === 'register') {
                    payload.role = this.authForm.role;
                    payload.admin_code = this.authForm.admin_code || null;
                }

                const response = await fetch(endpoint, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });

                const data = await response.json().catch(() => ({}));
                if (!response.ok) {
                    throw new Error(data.detail || '认证失败');
                }

                this.token = data.access_token;
                this.currentUser = { username: data.username, role: data.role };
                localStorage.setItem('accessToken', this.token);

                this.authForm.password = '';
                this.authForm.admin_code = '';
                this.messages = [];
                this.pendingChatFiles = [];
                this.sessionId = `session_${Date.now()}`;
                this.activeNav = 'newChat';
                await this.loadKnowledgeBases();
            } catch (error) {
                alert(error.message);
            } finally {
                this.authLoading = false;
            }
        },

        handleLogout() {
            this.stopIngestionJobPolling();
            this.token = '';
            this.currentUser = null;
            this.messages = [];
            this.sessions = [];
            this.documents = [];
            this.ingestionJobs = [];
            this.activeIngestionJob = null;
            this.pendingChatFiles = [];
            this.activeNav = 'newChat';
            this.showHistorySidebar = false;
            this.clearChatFileInput();
            localStorage.removeItem('accessToken');
        },

        handleCompositionStart() {
            this.isComposing = true;
        },

        handleCompositionEnd() {
            this.isComposing = false;
        },

        handleKeyDown(event) {
            if (event.key === 'Enter' && !event.shiftKey && !this.isComposing) {
                event.preventDefault();
                this.handleSend();
            }
        },

        handleStop() {
            if (this.abortController) {
                this.abortController.abort();
            }
        },

        triggerChatFilePicker() {
            this.$refs.chatAttachmentInput?.click();
        },

        clearChatFileInput() {
            if (this.$refs.chatAttachmentInput) {
                this.$refs.chatAttachmentInput.value = '';
            }
        },

        handleChatFileSelect(event) {
            const files = Array.from(event.target.files || []);
            if (!files.length) return;

            const existing = new Set(
                this.pendingChatFiles.map(file => `${file.name}:${file.size}:${file.lastModified}`)
            );
            const merged = [...this.pendingChatFiles];

            for (const file of files) {
                const key = `${file.name}:${file.size}:${file.lastModified}`;
                if (existing.has(key)) continue;
                merged.push(file);
                existing.add(key);
            }

            if (merged.length > this.chatAttachmentLimit) {
                alert(`单次最多上传 ${this.chatAttachmentLimit} 个聊天附件`);
            }
            this.pendingChatFiles = merged.slice(0, this.chatAttachmentLimit);
            this.clearChatFileInput();
        },

        removePendingChatFile(index) {
            this.pendingChatFiles.splice(index, 1);
            this.clearChatFileInput();
        },

        formatFileSize(bytes) {
            if (!bytes) return '0 B';

            const units = ['B', 'KB', 'MB', 'GB'];
            let size = bytes;
            let unitIndex = 0;
            while (size >= 1024 && unitIndex < units.length - 1) {
                size /= 1024;
                unitIndex += 1;
            }
            return `${unitIndex === 0 ? size.toFixed(0) : size.toFixed(1)} ${units[unitIndex]}`;
        },

        parseStoredUserMessage(rawText) {
            const source = rawText || '';
            const metaMatch = source.match(/\[ATTACHMENTS_META\]\n([\s\S]*?)\n\[ATTACHMENTS_META_END\]/);
            let attachments = [];

            if (metaMatch) {
                try {
                    const parsed = JSON.parse(metaMatch[1]);
                    attachments = Array.isArray(parsed.attachments) ? parsed.attachments : [];
                } catch (_) {
                    attachments = [];
                }
            }

            let text = source
                .replace(/\n?\[ATTACHMENTS_META\]\n[\s\S]*?\n\[ATTACHMENTS_META_END\]\n?/g, '\n')
                .replace(/\n?\[ATTACHMENT_CONTENT_BEGIN: .*?\]\n[\s\S]*?\n\[ATTACHMENT_CONTENT_END: .*?\]\n?/g, '\n')
                .replace(/\n{3,}/g, '\n\n')
                .trim();

            if (text === '(已发送附件)') {
                text = '';
            }

            return { text, attachments };
        },

        async handleSend() {
            if (!this.isAuthenticated) {
                alert('请先登录');
                return;
            }

            const text = this.userInput.trim();
            const files = [...this.pendingChatFiles];
            if ((!text && files.length === 0) || this.isLoading || this.isComposing) return;

            this.messages.push({
                text,
                isUser: true,
                attachments: files.map(file => ({
                    filename: file.name,
                    content_type: file.type || 'application/octet-stream',
                    summary: this.formatFileSize(file.size)
                }))
            });

            this.userInput = '';
            this.pendingChatFiles = [];
            this.clearChatFileInput();
            this.$nextTick(() => {
                this.resetTextareaHeight();
                this.scrollToBottom();
            });

            this.isLoading = true;
            this.messages.push({
                text: '',
                isUser: false,
                isThinking: true,
                ragTrace: null,
                ragSteps: [],
                hitlInterrupt: null,
                hitlResolved: false,
                citationsOpen: false,
                highlightedCitationId: null
            });
            const botMsgIdx = this.messages.length - 1;

            this.abortController = new AbortController();

            try {
                const formData = new FormData();
                formData.append('message', text);
                formData.append('session_id', this.sessionId);
                formData.append('kb_id', this.selectedKbId || 'default');
                formData.append('require_approval', this.requireHitlApproval ? 'true' : 'false');
                files.forEach(file => {
                    formData.append('files', file);
                });

                const response = await this.authFetch('/chat/stream', {
                    method: 'POST',
                    body: formData,
                    signal: this.abortController.signal
                });

                if (!response.ok) {
                    const error = await response.json().catch(() => ({}));
                    throw new Error(error.detail || `HTTP ${response.status}`);
                }

                await this.consumeSseResponse(response, botMsgIdx);
            } catch (error) {
                if (error.name === 'AbortError') {
                    this.messages[botMsgIdx].isThinking = false;
                    if (!this.messages[botMsgIdx].text) {
                        this.messages[botMsgIdx].text = '(已终止回答)';
                    } else {
                        this.messages[botMsgIdx].text += '\n\n_(回答已被终止)_';
                    }
                } else {
                    this.messages[botMsgIdx].isThinking = false;
                    this.messages[botMsgIdx].text = `出错了：${error.message}`;
                }
            } finally {
                this.isLoading = false;
                this.abortController = null;
                this.$nextTick(() => this.scrollToBottom());
            }
        },

        async consumeSseResponse(response, botMsgIdx) {
            const reader = response.body.getReader();
            const decoder = new TextDecoder();
            let buffer = '';

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;

                buffer += decoder.decode(value, { stream: true });

                let eventEndIndex;
                while ((eventEndIndex = buffer.indexOf('\n\n')) !== -1) {
                    const eventStr = buffer.slice(0, eventEndIndex);
                    buffer = buffer.slice(eventEndIndex + 2);

                    if (!eventStr.startsWith('data: ')) continue;

                    const dataStr = eventStr.slice(6);
                    if (dataStr === '[DONE]') continue;

                    try {
                        const data = JSON.parse(dataStr);
                        if (data.type === 'content') {
                            if (this.messages[botMsgIdx].isThinking) {
                                this.messages[botMsgIdx].isThinking = false;
                            }
                            this.messages[botMsgIdx].text += data.content;
                        } else if (data.type === 'trace') {
                            this.messages[botMsgIdx].ragTrace = data.rag_trace;
                            if ((!this.messages[botMsgIdx].ragSteps || !this.messages[botMsgIdx].ragSteps.length) && data.rag_trace?.tool_steps?.length) {
                                this.messages[botMsgIdx].ragSteps = data.rag_trace.tool_steps;
                            }
                        } else if (data.type === 'rag_step') {
                            if (!this.messages[botMsgIdx].ragSteps) {
                                this.messages[botMsgIdx].ragSteps = [];
                            }
                            this.messages[botMsgIdx].ragSteps.push(data.step);
                        } else if (data.type === 'hitl_interrupt') {
                            this.messages[botMsgIdx].isThinking = false;
                            this.messages[botMsgIdx].hitlInterrupt = data.interrupt || { action: 'external_tool', summary: '需要人工审批' };
                            this.messages[botMsgIdx].hitlResolved = false;
                        } else if (data.type === 'error') {
                            this.messages[botMsgIdx].isThinking = false;
                            this.messages[botMsgIdx].text += `\n[Error: ${data.content}]`;
                        }
                    } catch (error) {
                        console.warn('SSE parse error:', error);
                    }
                }

                this.$nextTick(() => this.scrollToBottom());
            }
        },

        async handleHitlDecision(botMsgIdx, approved) {
            const msg = this.messages[botMsgIdx];
            if (!msg || !msg.hitlInterrupt || msg.hitlResolved || this.isLoading) return;

            msg.hitlResolved = true;
            msg.hitlInterrupt = null;
            msg.isThinking = true;
            this.isLoading = true;
            this.abortController = new AbortController();

            try {
                const response = await this.authFetch('/chat/resume', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        session_id: this.sessionId,
                        approved: !!approved,
                        note: approved ? '用户已批准执行外部操作' : '用户拒绝外部操作，请直接基于已有知识回答'
                    }),
                    signal: this.abortController.signal
                });
                if (!response.ok) {
                    const error = await response.json().catch(() => ({}));
                    throw new Error(error.detail || `HTTP ${response.status}`);
                }
                await this.consumeSseResponse(response, botMsgIdx);
            } catch (error) {
                msg.isThinking = false;
                msg.text += `\n出错了：${error.message}`;
            } finally {
                this.isLoading = false;
                this.abortController = null;
                this.$nextTick(() => this.scrollToBottom());
            }
        },

        autoResize(event) {
            const textarea = event.target;
            textarea.style.height = 'auto';
            textarea.style.height = `${textarea.scrollHeight}px`;
        },

        resetTextareaHeight() {
            if (this.$refs.textarea) {
                this.$refs.textarea.style.height = 'auto';
            }
        },

        scrollToBottom() {
            if (this.$refs.chatContainer) {
                this.$refs.chatContainer.scrollTop = this.$refs.chatContainer.scrollHeight;
            }
        },

        handleNewChat() {
            if (!this.isAuthenticated) return;
            this.messages = [];
            this.pendingChatFiles = [];
            this.clearChatFileInput();
            this.sessionId = `session_${Date.now()}`;
            this.activeNav = 'newChat';
            this.showHistorySidebar = false;
        },

        handleClearChat() {
            if (confirm('确定要清空当前对话吗？')) {
                this.messages = [];
                this.pendingChatFiles = [];
                this.clearChatFileInput();
            }
        },

        async handleHistory() {
            if (!this.isAuthenticated) return;
            this.activeNav = 'history';
            this.showHistorySidebar = true;

            try {
                const response = await this.authFetch('/sessions');
                if (!response.ok) {
                    throw new Error('Failed to load sessions');
                }
                const data = await response.json();
                this.sessions = data.sessions;
            } catch (error) {
                alert(`加载历史记录失败：${error.message}`);
            }
        },

        async loadSession(sessionId) {
            this.sessionId = sessionId;
            this.showHistorySidebar = false;
            this.activeNav = 'newChat';

            try {
                const response = await this.authFetch(`/sessions/${encodeURIComponent(sessionId)}`);
                if (!response.ok) {
                    throw new Error('Failed to load session messages');
                }
                const data = await response.json();
                this.messages = data.messages.map(msg => {
                    if (msg.type === 'human') {
                        const parsed = this.parseStoredUserMessage(msg.content);
                        return {
                            text: parsed.text,
                            isUser: true,
                            attachments: parsed.attachments,
                            ragTrace: msg.rag_trace || null
                        };
                    }

                    return {
                        text: msg.content,
                        isUser: false,
                        ragTrace: msg.rag_trace || null,
                        ragSteps: msg.rag_trace?.tool_steps || []
                    };
                });

                this.$nextTick(() => {
                    this.scrollToBottom();
                });
            } catch (error) {
                alert(`加载会话失败：${error.message}`);
                this.messages = [];
            }
        },

        async deleteSession(sessionId) {
            if (!confirm(`确定要删除会话 "${sessionId}" 吗？`)) {
                return;
            }

            try {
                const response = await this.authFetch(`/sessions/${encodeURIComponent(sessionId)}`, {
                    method: 'DELETE'
                });
                const payload = await response.json().catch(() => ({}));
                if (!response.ok) {
                    throw new Error(payload.detail || 'Delete failed');
                }

                this.sessions = this.sessions.filter(session => session.session_id !== sessionId);

                if (this.sessionId === sessionId) {
                    this.messages = [];
                    this.sessionId = `session_${Date.now()}`;
                    this.activeNav = 'newChat';
                }

                if (payload.message) {
                    alert(payload.message);
                }
            } catch (error) {
                alert(`删除会话失败：${error.message}`);
            }
        },

        handleMetrics() {
            if (!this.isAuthenticated) return;
            this.activeNav = 'metrics';
            this.showHistorySidebar = false;
            this.loadMetrics();
        },

        async loadMetrics() {
            this.metricsLoading = true;
            try {
                const response = await this.authFetch('/metrics/summary?limit=20');
                if (!response.ok) return;
                this.metricsSummary = await response.json();
            } catch (_) {
                // Non-fatal
            } finally {
                this.metricsLoading = false;
            }
        },

        async clearSemanticCache(kbId = 'all') {
            if (!confirm('确定要清空 Redis 语义缓存吗？')) return;
            try {
                const response = await this.authFetch(`/cache/semantic?kb_id=${encodeURIComponent(kbId)}`, {
                    method: 'DELETE'
                });
                const data = await response.json().catch(() => ({}));
                if (!response.ok) throw new Error(data.detail || '清理失败');
                alert(data.message || '已清空缓存');
                await this.loadMetrics();
            } catch (error) {
                alert(`清理缓存失败：${error.message}`);
            }
        },

        async loadKnowledgeBases() {
            try {
                const response = await this.authFetch('/kbs');
                if (!response.ok) return;
                const data = await response.json();
                if (Array.isArray(data.knowledge_bases) && data.knowledge_bases.length) {
                    this.knowledgeBases = data.knowledge_bases;
                    if (!this.knowledgeBases.some(k => k.kb_id === this.selectedKbId)) {
                        this.selectedKbId = 'default';
                    }
                    if (!this.knowledgeBases.some(k => k.kb_id === this.adminKbId)) {
                        this.adminKbId = 'default';
                    }
                }
            } catch (_) {
                // Non-fatal
            }
        },

        selectAdminKb(kbId) {
            this.adminKbId = kbId || 'default';
            this.loadDocuments();
        },

        async createKnowledgeBase() {
            const name = (this.newKbForm.name || '').trim();
            if (!name) {
                alert('请输入知识库名称');
                return;
            }
            try {
                const response = await this.authFetch('/kbs', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        name,
                        description: (this.newKbForm.description || '').trim(),
                        is_public: !!this.newKbForm.is_public
                    })
                });
                const data = await response.json().catch(() => ({}));
                if (!response.ok) throw new Error(data.detail || '创建失败');
                this.newKbForm.name = '';
                this.newKbForm.description = '';
                await this.loadKnowledgeBases();
                this.adminKbId = data.kb_id;
                await this.loadDocuments();
            } catch (error) {
                alert(`创建知识库失败：${error.message}`);
            }
        },

        async deleteKnowledgeBase(kbId) {
            if (!confirm(`确定要删除知识库 "${kbId}" 及其下全部文档向量吗？`)) return;
            try {
                const response = await this.authFetch(`/kbs/${encodeURIComponent(kbId)}`, {
                    method: 'DELETE'
                });
                const data = await response.json().catch(() => ({}));
                if (!response.ok) throw new Error(data.detail || '删除失败');
                alert(data.message || '知识库已删除');
                this.adminKbId = 'default';
                await this.loadKnowledgeBases();
                await this.loadDocuments();
            } catch (error) {
                alert(`删除知识库失败：${error.message}`);
            }
        },

        formatLatency(ms) {
            const val = Number(ms || 0);
            if (!Number.isFinite(val) || val <= 0) return '0 ms';
            if (val >= 1000) return `${(val / 1000).toFixed(2)} s`;
            return `${val.toFixed(0)} ms`;
        },

        buildWaterfallSegments(stageTimings, totalMs) {
            const order = [
                ['cache_lookup_ms', '缓存'],
                ['intent_router_ms', '路由'],
                ['specialist_exec_ms', '检索/MCP'],
                ['synthesize_ms', '合成'],
                ['citation_verify_ms', '核验']
            ];
            const items = [];
            let sum = 0;
            for (const [key, label] of order) {
                const v = Number(stageTimings?.[key] || 0);
                if (v > 0) {
                    items.push({ key, label, ms: Math.round(v) });
                    sum += v;
                }
            }
            const denom = Math.max(sum, Number(totalMs || 0), 1);
            return items.map(it => ({
                ...it,
                pct: Math.max(8, Math.round((it.ms / denom) * 100))
            }));
        },

        handleSettings() {
            if (!this.isAdmin) {
                alert('仅管理员可访问文档管理');
                return;
            }
            this.activeNav = 'settings';
            this.showHistorySidebar = false;
            this.loadKnowledgeBases();
            this.loadDocuments();
            this.loadIngestionJobs();
            this.loadMcpServers(false);
        },

        async loadMcpServers(refresh = false) {
            this.mcpLoading = true;
            try {
                const response = await this.authFetch(`/mcp/servers?refresh=${refresh ? 'true' : 'false'}`);
                if (!response.ok) return;
                const data = await response.json();
                this.mcpServers = Array.isArray(data.servers) ? data.servers : [];
            } catch (_) {
                // Non-fatal
            } finally {
                this.mcpLoading = false;
            }
        },

        stopIngestionJobPolling() {
            if (this.jobPollTimer) {
                clearTimeout(this.jobPollTimer);
                this.jobPollTimer = null;
            }
        },

        async loadIngestionJobs() {
            try {
                const response = await this.authFetch('/documents/jobs?limit=10');
                if (!response.ok) return;
                const data = await response.json();
                this.ingestionJobs = Array.isArray(data.jobs) ? data.jobs : [];
            } catch (_) {
                // Non-fatal background refresh
            }
        },

        async pollIngestionJob(jobId) {
            this.stopIngestionJobPolling();
            try {
                const response = await this.authFetch(`/documents/jobs/${encodeURIComponent(jobId)}`);
                if (!response.ok) {
                    throw new Error(`HTTP ${response.status}`);
                }
                const job = await response.json();
                this.activeIngestionJob = job;
                this.uploadProgress = `[${job.progress}%] ${job.stage_message}`;

                if (job.status === 'completed') {
                    this.isUploading = false;
                    await Promise.all([this.loadDocuments(), this.loadIngestionJobs()]);
                    setTimeout(() => {
                        if (this.activeIngestionJob?.job_id === jobId) {
                            this.uploadProgress = '';
                            this.activeIngestionJob = null;
                        }
                    }, 4000);
                    return;
                }

                if (job.status === 'failed') {
                    this.isUploading = false;
                    this.uploadProgress = `入库失败：${job.error_message || job.stage_message}`;
                    await this.loadIngestionJobs();
                    return;
                }

                this.jobPollTimer = setTimeout(() => this.pollIngestionJob(jobId), 1000);
            } catch (error) {
                this.isUploading = false;
                this.uploadProgress = `轮询任务状态失败：${error.message}`;
            }
        },

        async loadDocuments() {
            this.documentsLoading = true;
            try {
                const response = await this.authFetch(`/documents?kb_id=${encodeURIComponent(this.adminKbId || 'default')}`);
                if (!response.ok) {
                    const data = await response.json().catch(() => ({}));
                    throw new Error(data.detail || 'Failed to load documents');
                }
                const data = await response.json();
                this.documents = data.documents;
            } catch (error) {
                alert(`加载文档列表失败：${error.message}`);
            } finally {
                this.documentsLoading = false;
            }
        },

        handleFileSelect(event) {
            const files = event.target.files;
            if (files && files.length > 0) {
                this.selectedFile = files[0];
                this.uploadProgress = '';
            }
        },

        async uploadDocument() {
            if (!this.selectedFile) {
                alert('请先选择文件');
                return;
            }

            this.isUploading = true;
            this.uploadProgress = '正在上传...';

            try {
                const formData = new FormData();
                formData.append('file', this.selectedFile);

                const response = await this.authFetch(`/documents/upload?kb_id=${encodeURIComponent(this.adminKbId || 'default')}`, {
                    method: 'POST',
                    body: formData
                });

                if (!response.ok) {
                    const error = await response.json().catch(() => ({}));
                    throw new Error(error.detail || 'Upload failed');
                }

                const data = await response.json();
                this.selectedFile = null;

                if (this.$refs.fileInput) {
                    this.$refs.fileInput.value = '';
                }

                if (data.job_id && data.status !== 'completed') {
                    this.uploadProgress = data.message || '文档已加入后台入库队列...';
                    await this.loadIngestionJobs();
                    await this.pollIngestionJob(data.job_id);
                    return;
                }

                this.uploadProgress = data.message;
                await Promise.all([this.loadDocuments(), this.loadIngestionJobs()]);
                this.isUploading = false;

                setTimeout(() => {
                    this.uploadProgress = '';
                }, 3000);
            } catch (error) {
                this.uploadProgress = `上传失败：${error.message}`;
                this.isUploading = false;
            }
        },

        async deleteDocument(filename) {
            if (!confirm(`确定要删除文档 "${filename}" 吗？这会同时删除 Milvus 中相关向量。`)) {
                return;
            }

            try {
                const response = await this.authFetch(`/documents/${encodeURIComponent(filename)}?kb_id=${encodeURIComponent(this.adminKbId || 'default')}`, {
                    method: 'DELETE'
                });

                if (!response.ok) {
                    const error = await response.json().catch(() => ({}));
                    throw new Error(error.detail || 'Delete failed');
                }

                const data = await response.json();
                alert(data.message);
                await this.loadDocuments();
            } catch (error) {
                alert(`删除文档失败：${error.message}`);
            }
        },

        getFileIcon(fileType) {
            if (fileType === 'PDF') return 'fas fa-file-pdf';
            if (fileType === 'Word') return 'fas fa-file-word';
            if (fileType === 'Excel') return 'fas fa-file-excel';
            return 'fas fa-file';
        }
    },
    watch: {
        messages: {
            handler() {
                this.$nextTick(() => {
                    this.scrollToBottom();
                });
            },
            deep: true
        }
    }
}).mount('#app');
