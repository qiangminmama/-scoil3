FROM nginx:stable-alpine

# The production build of frontend/ (vite build). Nothing here needs Node at run time.
COPY dist/ /usr/share/nginx/html/
COPY nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 8080
