// The dot Windows lays over the taskbar button while answers wait to be seen
// (utils/attentionNotifier.js): an emerald disc with a white rim, at 16 px
// and 32 px (200 % scaling). Embedded as data URLs so the packaged app needs
// no file beside the main bundle. The count itself is in the overlay's
// description (read by screen readers) and in the app's sidebar.

export const OVERLAY_DOT_16 =
  "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAYAAAAf8/9hAAAAeklEQVR42mP4//8/AxYsAcSRQFwNxZFQMQy12DTO/Y8bzEU3CFmzBRA/BqkS2NmIFUPBY6haFANApj7GpRGLQY9hLoEZMBefzThcMhdmgAQpmtEMkWCAhjC5BkQyQKOJXAOqqWIAxV6gOBApjkaqJCSKkzJVMhNZ2RkAZljaz/IdCbUAAAAASUVORK5CYII=";

export const OVERLAY_DOT_32 =
  "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAYAAABzenr0AAAA4ElEQVR42s2XwQ2FIAyGvXt5967EKh2BgwMw0NuCFZiEhwkvqaaKVbAl+S/G9P9CC7RTznkSCopcERb5KqzfQBpPYroaxdxesf4LPQDmopDvr1Bj3AJYtzTtI36+y6mYlWosEQBKjS+A4FUAfGLcAMEWgOtpfgDhjgBmmvNe5gxEooVJAcIocwYi7AFgxNY3UgEUwI82ZyA8BYgKAPEPAG+ZMxCwOXoKAG5z8SgA4KsFyBWiCQD1FKgXofoxVL+ITFzF6o+R+nNsoiFRb8lMNKUm2nITg4mJ0czEcDp8PP8B73hPnv/+Dn8AAAAASUVORK5CYII=";

/**
 * The overlay as a NativeImage carrying both sizes.
 * @param {{createEmpty: () => object}} nativeImage - Electron's nativeImage
 */
export function createOverlayDot(nativeImage) {
  const image = nativeImage.createEmpty();
  image.addRepresentation({ scaleFactor: 1, dataURL: OVERLAY_DOT_16 });
  image.addRepresentation({ scaleFactor: 2, dataURL: OVERLAY_DOT_32 });
  return image;
}
