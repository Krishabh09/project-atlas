# ATLAS-6R Cell 04 shift handover

`store.js` is the repository-backed handover. Each record includes a status, a finding and concrete source references. Review changes in Git so the handover survives machine and process restarts.

In the simulator, open **Engineering Black Box (L2)** and use **Export Handover** for a complete snapshot. From the repository root, the equivalent Node command is:

```bash
node --input-type=module -e "import { exportHandover } from './candidate/black-box/store.js'; console.log(JSON.stringify(await exportHandover(), null, 2));"
```

For focused review, call `queryEntries({ text: 'slip', status: 'contradicted' })` from the same module. Read the verified limits and the workcell changes first, then open the cited files if a claim needs further investigation.
