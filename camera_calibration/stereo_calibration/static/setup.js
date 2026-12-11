// Board identity and setup controls. Calibration geometry is validated by the server.
export function boardIdentity(board) {
    const count = Math.floor(board.columns * board.rows / 2);
    return JSON.stringify([board.columns, board.rows, board.dictionary, board.legacy,
        board.marker_ids ?? Array.from({length: count}, (_, i) => i),
        Number((board.marker_mm / board.square_mm).toFixed(10))]);
}

export function scaledBoard(board, square) {
    return {...board, nominal_square_mm: board.nominal_square_mm ?? board.square_mm,
        square_mm: square, marker_mm: square * board.marker_mm / board.square_mm};
}

export class BoardSetup {
    constructor({request, notify, changed, node = id => document.getElementById(id)}) {
        Object.assign(this, {request, notify, changed, node});
        this.presets = {};
        this.previewRevision = 0;
        node('preset').addEventListener('change', () => {
            node('square').value = this.presets[node('preset').value].square_mm;
            this.showBoard();
        });
        node('square').addEventListener('input', () => this.metadata());
        node('boardJson').addEventListener('change', () => this.importBoard());
        node('downloadBoard').addEventListener('click', event => {
            event.preventDefault();
            this.download().catch(error => notify(error.message));
        });
    }
    add(key, board, label) {
        this.presets[key] = board;
        let option = Array.from(this.node('preset').options).find(option => option.value === key);
        if (!option) {
            option = document.createElement('option');
            option.value = key;
            this.node('preset').append(option);
        }
        option.textContent = label ?? `${board.columns} × ${board.rows} · ${board.square_mm} mm · ${board.dictionary}`;
    }
    load(presets) {
        this.node('preset').replaceChildren();
        for (const [key, value] of Object.entries(presets)) this.add(key, value);
    }
    initialize(state) {
        let key = Object.keys(this.presets).find(key => boardIdentity(this.presets[key]) === boardIdentity(state.board));
        if (!key) {
            key = 'saved';
            this.add(key, state.board, 'Saved session board');
        }
        this.node('preset').value = key;
        this.node('square').value = state.board.square_mm;
        for (const key of ['width', 'height', 'fps']) this.node(key).value = state.camera[key];
        this.node('swap').checked = state.camera.swap;
        this.node('lensModel').value = state.camera.lens_model ?? 'fisheye';
        this.node('pixelFormat').value = state.camera.pixel_format ?? 'MJPG';
        this.showBoard();
    }
    selected() {
        return scaledBoard(this.presets[this.node('preset').value], Number(this.node('square').value));
    }
    nominal() {
        const source = this.presets[this.node('preset').value];
        return scaledBoard(source, source.nominal_square_mm ?? source.square_mm);
    }
    metadata() {
        const b = this.selected();
        this.node('boardMeta').textContent = `${b.columns} × ${b.rows} squares · ${(b.columns - 1) * (b.rows - 1)} corners · ${b.dictionary} · ${b.legacy ? 'legacy' : 'modern'} layout. Nominal ${b.nominal_square_mm} mm; measured ${b.square_mm} mm squares.`;
    }
    async showBoard() {
        this.metadata();
        const revision = ++this.previewRevision;
        try {
            const result = await this.request('/api/boards/inspect', this.nominal(), false);
            if (revision === this.previewRevision) this.node('boardPreview').src = result.preview;
        } catch (error) { this.notify(error.message); }
    }
    async importBoard() {
        const file = this.node('boardJson').files[0];
        if (!file) return;
        try {
            const text = await file.text();
            const value = JSON.parse(text);
            const board = {...(value.board ?? value)};
            board.reference_id = value.id ?? file.name;
            const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
            board.reference_sha256 = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('');
            board.nominal_square_mm ??= board.square_mm;
            const result = await this.request('/api/boards/inspect', board, false);
            this.add('custom', result.board, `Custom · ${file.name}`);
            this.node('preset').value = 'custom';
            this.node('square').value = result.board.square_mm;
            this.changed();
            await this.showBoard();
        } catch (error) { this.notify(`Board JSON: ${error.message}`); }
    }
    async download() {
        const response = await fetch('/api/board.pdf', {method: 'POST',
            headers: {'Content-Type': 'application/json'}, body: JSON.stringify(this.nominal())});
        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail ?? 'Could not create board PDF.');
        }
        const url = URL.createObjectURL(await response.blob());
        const link = document.createElement('a');
        link.href = url;
        link.download = 'charuco-board.pdf';
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    }
}
