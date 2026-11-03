// Help: docs/USER_GUIDE_VISUAL.md rendered as a navigable page tree (help_docs_window.py):
// H1 headings are root pages, H2 headings their children, a search box filters pages, and
// `![][imageN]` references resolve to docs/images/imageN.*. "Replay Tutorial" restarts the tour.
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_markdown_plus/flutter_markdown_plus.dart';
import 'package:path/path.dart' as p;
import 'package:url_launcher/url_launcher.dart';

import '../core/paths.dart';
import 'theme.dart';
import 'widgets.dart';

class HelpPage {
  HelpPage({required this.title, required this.level, this.content = ''});
  final String title;
  final int level;
  String content;
  final List<HelpPage> children = [];
}

final _headingRe = RegExp(r'^(#{1,6})\s+(.+)$');
final _imageRefRe = RegExp(r'!\[[^\]]*\]\[([^\]]+)\]');
final _refDefRe = RegExp(r'^\[([^\]]+)\]:\s*(\S+)\s*$');
const _imageExts = ['.png', '.jpg', '.jpeg', '.gif', '.webp', '.svg', '.PNG', '.JPG'];

/// parse_markdown_into_pages: `#` -> root page, `##` -> child, deeper headings stay in the body.
List<HelpPage> parseHelpPages(String markdown) {
  final roots = <HelpPage>[];
  HelpPage? root;
  HelpPage? current;
  final body = <String>[];
  void flush() {
    if (current == null) {
      body.clear();
      return;
    }
    final text = body.join('\n').trim();
    if (text.isNotEmpty) current.content = current.content.isEmpty ? text : "${current.content}\n\n$text";
    body.clear();
  }

  for (final line in markdown.split('\n')) {
    if (_refDefRe.hasMatch(line.trim())) continue;
    final m = _headingRe.firstMatch(line);
    if (m == null) {
      body.add(line);
      continue;
    }
    final level = m[1]!.length;
    final titleLine = line.substring(level).trimLeft();
    final title = titleLine.replaceAll(_imageRefRe, '').trim();
    final headingImages = _imageRefRe.allMatches(titleLine).map((x) => x[1]!).toList();
    if (level == 1) {
      flush();
      root = HelpPage(title: title.isEmpty ? 'Untitled' : title, level: 1);
      roots.add(root);
      current = root;
      for (final r in headingImages) {
        body.add('![][$r]');
      }
    } else if (level == 2) {
      flush();
      if (root == null) {
        current = HelpPage(title: title.isEmpty ? 'Untitled' : title, level: 1);
        roots.add(current);
      } else {
        current = HelpPage(title: title.isEmpty ? 'Untitled' : title, level: 2);
        root.children.add(current);
      }
      for (final r in headingImages) {
        body.add('![][$r]');
      }
    } else {
      body.add(line);
    }
  }
  flush();
  return roots;
}

Map<String, String> parseRefDefs(String markdown) {
  final defs = <String, String>{};
  for (final line in markdown.split('\n')) {
    final m = _refDefRe.firstMatch(line.trim());
    if (m != null) defs[m[1]!] = m[2]!;
  }
  return defs;
}

String? resolveImagePath(String refId, String docsDir, Map<String, String> defs) {
  final def = defs[refId];
  if (def != null) {
    final cand = p.normalize(p.join(docsDir, def));
    if (File(cand).existsSync()) return cand;
  }
  for (final ext in _imageExts) {
    final cand = p.join(docsDir, 'images', '$refId$ext');
    if (File(cand).existsSync()) return cand;
  }
  return null;
}

Future<void> showHelpWindow(BuildContext context, {required VoidCallback onReplayTutorial}) async {
  final guide = File(Paths.helpGuidePath);
  if (!guide.existsSync()) {
    return showMessage(context, 'Help Unavailable', 'Help guide not found:\n${guide.path}');
  }
  final text = guide.readAsStringSync();
  if (!context.mounted) return;
  await showDialog<void>(
    context: context,
    builder: (_) => HelpWindow(markdown: text, docsDir: Paths.docsDir, onReplayTutorial: onReplayTutorial),
  );
}

class HelpWindow extends StatefulWidget {
  const HelpWindow({super.key, required this.markdown, required this.docsDir, required this.onReplayTutorial});
  final String markdown;
  final String docsDir;
  final VoidCallback onReplayTutorial;
  @override
  State<HelpWindow> createState() => _HelpWindowState();
}

class _HelpWindowState extends State<HelpWindow> {
  late final List<HelpPage> _pages = parseHelpPages(widget.markdown);
  late final Map<String, String> _defs = parseRefDefs(widget.markdown);
  late final List<(HelpPage, String)> _entries = [
    for (final r in _pages) ...[(r, r.title), for (final c in r.children) (c, '    ${c.title}')]
  ];
  String _query = '';
  HelpPage? _selected;
  final _scroll = ScrollController();

  @override
  void initState() {
    super.initState();
    _selected = _entries.isEmpty ? null : _entries.first.$1;
  }

  List<String> get _terms => _query.toLowerCase().split(RegExp(r'\s+')).where((t) => t.isNotEmpty).toList();

  bool _matches(HelpPage page) {
    final terms = _terms;
    if (terms.isEmpty) return true;
    final hay = '${page.title}\n${page.content}'.toLowerCase();
    return terms.every(hay.contains);
  }

  /// Rewrites `![][imageN]` to file URIs flutter_markdown can load. A root page with no
  /// body of its own shows its sections inline.
  String _renderable(HelpPage page) {
    var text = page.content;
    if (text.trim().isEmpty && page.children.isNotEmpty) {
      text = page.children.map((c) => '## ${c.title}\n\n${c.content}').join('\n\n');
    }
    text = text.replaceAllMapped(_imageRefRe, (m) {
      final path = resolveImagePath(m[1]!, widget.docsDir, _defs);
      return path == null ? '' : '![${m[1]}](${Uri.file(path)})';
    });
    return text;
  }

  @override
  Widget build(BuildContext context) {
    final visible = _entries.where((e) => _matches(e.$1)).toList();
    if (_selected != null && !visible.any((e) => identical(e.$1, _selected))) {
      _selected = visible.isEmpty ? null : visible.first.$1;
    }
    return Dialog(
      insetPadding: const EdgeInsets.all(24),
      child: SizedBox(
        width: 1000,
        height: 700,
        child: Column(children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 12, 8, 0),
            child: Row(children: [
              Text('SharkEye Help', style: Theme.of(context).textTheme.titleLarge),
              const Spacer(),
              IconButton(onPressed: () => Navigator.of(context).pop(), icon: const Icon(Icons.close)),
            ]),
          ),
          Expanded(
            child: Row(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
              SizedBox(
                width: 260,
                child: Padding(
                  padding: const EdgeInsets.fromLTRB(12, 8, 0, 12),
                  child: Column(children: [
                    TextField(
                      decoration: const InputDecoration(hintText: 'Search help…', prefixIcon: Icon(Icons.search, size: 18)),
                      onChanged: (v) => setState(() => _query = v),
                    ),
                    const SizedBox(height: 8),
                    Expanded(
                      child: TableFrame(
                        child: ListView(children: [
                          for (final e in visible)
                            ListTile(
                              dense: true,
                              selected: identical(e.$1, _selected),
                              selectedTileColor: selectionColor(context),
                              title: Text(e.$2, style: TextStyle(fontWeight: e.$1.level == 1 ? FontWeight.w600 : FontWeight.normal)),
                              onTap: () => setState(() {
                                _selected = e.$1;
                                _scroll.jumpTo(0);
                              }),
                            ),
                        ]),
                      ),
                    ),
                    const SizedBox(height: 8),
                    QButton('Replay Tutorial', expand: true, onPressed: () {
                      Navigator.of(context).pop();
                      widget.onReplayTutorial();
                    }),
                  ]),
                ),
              ),
              Expanded(
                child: Padding(
                  padding: const EdgeInsets.fromLTRB(16, 8, 16, 12),
                  child: _selected == null
                      ? Center(child: Text('No help pages match your search.', style: TextStyle(color: subtleText(context))))
                      : Scrollbar(
                          controller: _scroll,
                          child: SingleChildScrollView(
                            controller: _scroll,
                            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                              Text(_selected!.title, style: Theme.of(context).textTheme.headlineSmall),
                              const SizedBox(height: 12),
                              MarkdownBody(
                                data: _renderable(_selected!),
                                selectable: true,
                                imageBuilder: (uri, title, alt) => Padding(
                                  padding: const EdgeInsets.symmetric(vertical: 8),
                                  child: Container(
                                    color: const Color(0xFFDCDCDC),
                                    padding: const EdgeInsets.all(16),
                                    child: Image.file(File(uri.toFilePath()), fit: BoxFit.contain),
                                  ),
                                ),
                                onTapLink: (text, href, title) {
                                  if (href != null) launchUrl(Uri.parse(href));
                                },
                              ),
                            ]),
                          ),
                        ),
                ),
              ),
            ]),
          ),
        ]),
      ),
    );
  }
}
