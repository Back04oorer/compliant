/** Stable, complete camera selection. Discovery never changes the active camera. */
export class CameraPicker {
    constructor({request, node = id => document.getElementById(id), changed = () => {}}) {
        this.request = request;
        this.node = node;
        this.changed = changed;
        this.devices = [];
        this.initialized = false;
        this.locked = false;
        this.sizeEdited = false;
        node('device').addEventListener('change', () => {
            this.activeSize = null;
            this.sizeEdited = false;
            this.customVisibility();
            this.fillDimensions();
            this.status();
            changed();
        });
        node('customDevice').addEventListener('input', () => {
            this.activeSize = null;
            this.sizeEdited = false;
            this.fillDimensions();
            this.status();
            changed();
        });
        for (const key of ['width', 'height']) node(key).addEventListener('input', () => {
            this.sizeEdited = true;
            this.status();
        });
        node('refreshCameras').addEventListener('click', () => this.refresh());
    }

    get value() {
        return this.node('device').value === 'custom'
            ? this.node('customDevice').value.trim() : this.node('device').value;
    }

    initialize(value, {locked = false, actual = null} = {}) {
        this.initialized = true;
        this.locked = locked;
        this.sizeEdited = false;
        this.activeSize = actual?.width && actual?.height ? actual : null;
        this.render(String(value));
        this.fillDimensions();
        this.status();
    }

    load(devices) {
        this.devices = [...devices].sort((a, b) => a.index - b.index);
        const custom = this.node('device').value === 'custom';
        this.render(custom ? this.value : this.value || '0', custom);
        this.fillDimensions();
        this.status();
    }

    get selected() {
        return this.devices.find(device => String(device.index) === this.value || device.path === this.value);
    }

    /** A size the camera offers as side-by-side stereo, or null when its sizes are unknown. */
    offersStereo(mode) {
        const sizes = this.selected?.sizes;
        if (!sizes || !mode) return null;
        return sizes.some(size => size.width === mode.width && size.height === mode.height)
            && mode.width >= 2 * mode.height && mode.width <= 4 * mode.height;
    }

    /** The camera's largest side-by-side size when its sizes are known (a calibration
     * applies only to the mode it was captured in, so the default is never just whatever is
     * streaming, including this app's own startup stream); otherwise the running stream,
     * then the size the driver was left at. */
    get dimensions() {
        return this.selected?.stereo || this.activeSize || this.selected?.format;
    }

    /** The camera's side-by-side sizes, largest first (empty when unknown). */
    get stereoModes() {
        return this.selected?.stereo_modes || [];
    }

    observeActual(device, actual) {
        if (!actual?.width || !actual?.height) return;
        const matches = String(device) === this.value || this.selected?.path === String(device)
            || String(this.selected?.index) === String(device);
        if (!matches || (this.activeSize?.width === actual.width && this.activeSize?.height === actual.height)) return;
        this.activeSize = actual;
        this.fillDimensions();
        this.status();
    }

    fillDimensions() {
        if (!this.initialized || this.locked || this.sizeEdited) return;
        const mode = this.dimensions;
        if (!mode || !Number.isInteger(mode.width) || mode.width < 2 || mode.width % 2
            || !Number.isInteger(mode.height) || mode.height < 1) return;
        const changed = ['width', 'height'].some(key => Number(this.node(key).value) !== mode[key]);
        for (const key of ['width', 'height']) this.node(key).value = String(mode[key]);
        if (changed) this.changed();
    }

    render(selected, preserveCustom = false) {
        const select = this.node('device');
        const options = this.devices.map(device => {
            const value = String(device.index);
            return [value, `${device.name} · ${device.path ?? `/dev/video${value}`}${device.error ? ' · access unavailable' : ''}`];
        });
        if (!options.some(([value]) => value === selected) && /^\d+$/.test(selected)) {
            options.unshift([selected, `Camera ${selected} · not detected`]);
        }
        options.push(['custom', 'Custom device path or index…']);
        select.replaceChildren(...options.map(([value, text]) => {
            const option = document.createElement('option');
            option.value = value;
            option.textContent = text;
            return option;
        }));
        if (preserveCustom || !/^\d+$/.test(selected)) {
            select.value = 'custom';
            this.node('customDevice').value = selected;
        } else {
            select.value = selected;
        }
        this.customVisibility();
        this.status();
    }

    customVisibility() {
        const custom = this.node('device').value === 'custom';
        this.node('customDeviceField').hidden = !custom;
        this.node('customDevice').disabled = !custom;
        this.node('customDevice').required = custom;
    }

    status() {
        const selected = this.selected;
        const count = this.devices.length;
        this.node('cameraStatus').textContent = `${count} camera input${count === 1 ? '' : 's'} found. `
            + (selected?.error ? `Cannot inspect selected input: ${selected.error}.`
                : /^\d+$/.test(this.value) && !selected ? 'Selected input is not detected. Connect it and refresh.'
                : 'Connect another camera, then refresh the list.');
        this.node('cameraSizeStatus').textContent = this.locked
            ? 'Saved session dimensions are fixed.'
            : this.sizeText();
        this.node('cameraSizeStatus').classList?.toggle('warning', !this.locked && this.sizeWarning());
        this.node('cameraSizeStatus').title = selected?.format_error || '';
    }

    sizeText() {
        const selected = this.selected;
        if (selected?.sizes && !selected.stereo) {
            return 'This camera offers no side-by-side stereo size. Select the stereo camera.';
        }
        const mode = this.dimensions;
        if (!mode) return 'Dimensions unavailable; enter full stereo width and image height.';
        const entered = {width: Number(this.node('width').value), height: Number(this.node('height').value)};
        const modes = this.stereoModes;
        const offered = modes.length > 1
            ? ` This camera offers ${modes.map(m => `${m.width} × ${m.height}`).join(', ')}.` : '';
        if (this.sizeEdited && this.offersStereo(entered) === false) {
            return `${entered.width} × ${entered.height} is not a side-by-side stereo size of this camera; `
                + `its largest stereo size is ${selected.stereo.width} × ${selected.stereo.height}.${offered}`;
        }
        if (selected?.stereo && this.offersStereo(entered)
            && (entered.width !== selected.stereo.width || entered.height !== selected.stereo.height)) {
            return `${entered.width} × ${entered.height} is smaller than this camera's largest stereo size, `
                + `${selected.stereo.width} × ${selected.stereo.height}. A calibration applies only to the mode `
                + 'it is captured in: choose the mode the program that will use it runs at.' + offered;
        }
        const source = selected?.stereo && mode === selected.stereo ? "Camera's largest stereo size" : 'Detected full stereo frame';
        return `${source}: ${mode.width} × ${mode.height}.${offered} `
            + (this.sizeEdited ? 'Your edited dimensions are kept.' : 'Filled automatically; use the mode the program that will use this calibration runs at.');
    }

    /** Whether the entered size is not offered or smaller than the camera's largest. */
    sizeWarning() {
        const stereo = this.selected?.stereo;
        if (!stereo) return false;
        const entered = {width: Number(this.node('width').value), height: Number(this.node('height').value)};
        return entered.width !== stereo.width || entered.height !== stereo.height;
    }

    async refresh() {
        if (this.refreshing) return;
        this.refreshing = true;
        this.node('refreshCameras').disabled = true;
        this.node('cameraStatus').textContent = 'Refreshing camera inputs…';
        try {
            const {devices} = await this.request('/api/cameras');
            // Read the current choice when the response arrives, including edits made in flight.
            this.load(devices);
        } catch (error) {
            this.node('cameraStatus').textContent = `Could not refresh cameras: ${error.message}. Previous choices kept.`;
        } finally {
            this.refreshing = false;
            this.node('refreshCameras').disabled = false;
        }
    }
}

/** Name the programs holding this app's camera and stop them only after confirmation. */
export class CameraTakeover {
    constructor({request, apply, notify, confirm = text => window.confirm(text),
                 node = id => document.getElementById(id)}) {
        Object.assign(this, {request, apply, notify, confirm, node});
        this.key = '';
        this.holders = [];
        node('takeOver').addEventListener('click', () => this.takeOver());
    }

    static describe(holders) {
        return holders.map(h => `PID ${h.pid} (${h.user}): ${h.command}`).join('\n');
    }

    /** Re-check whenever the camera error changes; hide when nothing else holds it. */
    async update(state) {
        const key = state.error && !state.replay ? `${state.workspace_id}|${state.error}` : '';
        if (key === this.key) return;
        this.key = key;
        this.show([]);
        if (!key) return;
        try {
            const result = await this.request(`/api/camera/holders?workspace_id=${encodeURIComponent(state.workspace_id)}`);
            if (key === this.key) this.show(result.holders);
        } catch {
            // The error notice already explains the camera failure.
        }
    }

    show(holders) {
        this.holders = holders;
        this.node('cameraHolders').hidden = !holders.length;
        this.node('cameraHoldersList').textContent = CameraTakeover.describe(holders);
        const foreign = holders.find(h => !h.own);
        this.node('takeOver').disabled = !!foreign;
        this.node('cameraHoldersHint').textContent = foreign
            ? `PID ${foreign.pid} belongs to user ${foreign.user}; close it from that account.`
            : 'Taking over stops these programs, the same as closing them. Anything they are doing stops with them.';
    }

    async takeOver() {
        const holders = this.holders;
        if (!holders.length || !this.confirm(`Stop these programs and use the camera here?\n\n${CameraTakeover.describe(holders)}`)) return;
        this.node('takeOver').disabled = true;
        try {
            this.apply(await this.request('/api/camera/take-over', {pids: holders.map(h => h.pid)}));
        } catch (error) {
            this.notify(error.message);
            this.key = '';  // Look again: the holders may have changed.
        } finally {
            this.node('takeOver').disabled = false;
        }
    }
}
