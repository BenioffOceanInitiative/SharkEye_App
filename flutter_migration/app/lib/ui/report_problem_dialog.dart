// "Report a Problem": name / email / feedback (750 chars) POSTed as JSON (report_problem.py).
import 'package:flutter/material.dart';

import '../core/cloud.dart';
import '../core/settings.dart';
import 'theme.dart';
import 'widgets.dart';

Future<void> showReportProblemDialog(BuildContext context, AppSettings settings) {
  return showDialog<void>(context: context, builder: (_) => ReportProblemDialog(settings: settings));
}

class ReportProblemDialog extends StatefulWidget {
  const ReportProblemDialog({super.key, required this.settings});
  final AppSettings settings;
  @override
  State<ReportProblemDialog> createState() => _ReportProblemDialogState();
}

class _ReportProblemDialogState extends State<ReportProblemDialog> {
  late final _name = TextEditingController(text: widget.settings.value('feedback_name'));
  late final _email = TextEditingController(text: widget.settings.value('feedback_email'));
  final _feedback = TextEditingController();
  bool _sending = false;

  int get _remaining => feedbackMaxChars - _feedback.text.length;

  Future<void> _share() async {
    final name = _name.text.trim(), email = _email.text.trim(), feedback = _feedback.text.trim();
    if (name.isEmpty) return showMessage(context, 'Name Required', 'Please enter your name.');
    if (email.isEmpty) return showMessage(context, 'Email Required', 'Please enter your email.');
    if (feedback.isEmpty) return showMessage(context, 'Feedback Required', 'Please enter your feedback.');
    if (!email.contains('@')) {
      return showMessage(context, 'Invalid Email', 'Please enter a valid email address, or leave the field blank.');
    }
    setState(() => _sending = true);
    try {
      final payload = await buildFeedbackPayload(name, email, feedback);
      await submitFeedback(payload);
    } catch (e) {
      if (!mounted) return;
      setState(() => _sending = false);
      await showMessage(context, 'Send Failed', 'Could not share feedback with the team:\n$e');
      return;
    }
    widget.settings.setValue('feedback_name', name);
    widget.settings.setValue('feedback_email', email);
    if (!mounted) return;
    await showMessage(context, 'Thank You', 'Your feedback has been shared with the team.');
    if (mounted) Navigator.of(context).pop();
  }

  @override
  Widget build(BuildContext context) {
    return AlertDialog(
      title: const Text('Report a Problem'),
      content: SizedBox(
        width: 520,
        height: 440,
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          const Text('Name:'),
          const SizedBox(height: 4),
          TextField(controller: _name),
          const SizedBox(height: 10),
          const Text('Email:'),
          const SizedBox(height: 4),
          TextField(controller: _email),
          const SizedBox(height: 10),
          Text('Feedback ($_remaining characters remaining):'),
          const SizedBox(height: 4),
          Expanded(
            child: TextField(
              controller: _feedback,
              maxLength: feedbackMaxChars,
              maxLines: null,
              expands: true,
              textAlignVertical: TextAlignVertical.top,
              decoration: const InputDecoration(hintText: 'Describe the problem…', counterText: ''),
              onChanged: (_) => setState(() {}),
            ),
          ),
          const SizedBox(height: 10),
          QButton(_sending ? 'Submitting…' : 'Submit',
              expand: true, primary: true, onPressed: _feedback.text.trim().isEmpty || _sending ? null : _share),
        ]),
      ),
      actions: [TextButton(onPressed: () => Navigator.of(context).pop(), child: const Text('Close'))],
    );
  }
}
