window.NEWSLENS_API = ['localhost', '127.0.0.1'].includes(window.location.hostname)
  ? 'http://127.0.0.1:8000'
  : 'https://newslens-fake-news-api.onrender.com';
