const input = document.getElementById('key');
const msg = document.getElementById('msg');

async function save() {
  const result = await window.pet.setKey(input.value);
  msg.textContent = result.ok ? 'Saved.' : result.message;
  msg.className = result.ok ? 'msg ok' : 'msg';
  if (result.ok) input.value = '';
}

document.getElementById('save').addEventListener('click', save);
input.addEventListener('keydown', (e) => { if (e.key === 'Enter') save(); });
document.getElementById('clear').addEventListener('click', async () => {
  await window.pet.clearKey();
  msg.textContent = 'Key removed.';
  msg.className = 'msg ok';
});
input.focus();
